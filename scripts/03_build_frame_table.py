#!/usr/bin/env python
"""청크별 프레임 표 생성 → $DATA_ROOT/frames/<chunk>.parquet

행 = 원본 프레임 (10 Hz). 열:
  frame, speed, theta, x, y, gps_x, gps_y, command, is_junction, should_brake, should_slow,
  tp_x, tp_y                       : 목표점 (x_command,y_command) ego 좌표계
  wp_0x..wp_4y                     : GT 웨이포인트 5개 (5,10,15,20,25 프레임 뒤 ego 위치, ego 좌표계) — LMDrive 와 동일
  nav_id, nav_start, nav_end, nav_arg0 : 지시문 구간 (navigation_instruction_list)
  notice_id, notice_frame          : 이 프레임을 '트리거'로 갖는 notice (없으면 -1)
  ev_id, ev_frame, ev_t            : 사건 윈도우 태그. ev_t = frame - ev_frame (사건 ±window 안이면 값, 아니면 NaN)
  ped_present, bike_present, veh_present, jveh_present, red_present : measurements 플래그 (len>0)
  d_walker, d_vehicle, ttc_walker, ttc_vehicle, new_actor_d : actors_data 로 재유도 (없으면 NaN)
  town, weather, split
"""
import argparse, json, os, sys, math
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config, load_chunks, raw_dir, frames_path

A_IDS = {50: "ped", 51: "bike"}
B_IDS = {53: "redveh_left", 54: "redveh_ahead"}
EV_PRE, EV_POST = 20, 30  # 사건 윈도우: 트리거 2 s 전 ~ 3 s 후 (10 Hz)


def rot(theta):
    a = math.pi / 2 + theta
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def load_measurements(rd):
    p_all = os.path.join(rd, "measurements_all.json")
    if os.path.exists(p_all):
        return json.load(open(p_all))
    md = os.path.join(rd, "measurements")
    n = len([f for f in os.listdir(md) if f.endswith(".json")])
    out = []
    for i in range(n):
        p = os.path.join(md, "%04d.json" % i)
        if not os.path.exists(p):
            break
        out.append(json.load(open(p)))
    return out


def actor_features(rd, meas):
    """actors_data 로 최근접 보행자/차량 거리, TTC, 신규 등장 액터의 첫 등장 거리."""
    ad = os.path.join(rd, "actors_data")
    mf = os.path.join(rd, "measurements_full")   # HF 배포본: actors_data 가 measurements_full/%04d.json["actors_data"] 에 병합돼 있음
    n = len(meas)
    cols = {k: np.full(n, np.nan, dtype=np.float32) for k in ("d_walker", "d_vehicle", "ttc_walker", "ttc_vehicle", "new_actor_d")}
    src = "actors" if os.path.isdir(ad) else ("full" if os.path.isdir(mf) else None)
    if src is None:
        return cols
    prev_d = {}
    seen = set()
    for i in range(n):
        p = os.path.join(ad if src == "actors" else mf, "%04d.json" % i)
        if not os.path.exists(p):
            continue
        try:
            actors = json.load(open(p))
            if src == "full":
                actors = actors.get("actors_data", {})
        except Exception:
            continue
        ex, ey = meas[i].get("x", meas[i]["gps_x"]), meas[i].get("y", meas[i]["gps_y"])
        best = {1: (np.inf, np.nan), 0: (np.inf, np.nan)}
        new_d = np.nan
        cur_d = {}
        for aid, a in actors.items():
            t = a.get("tpe", -1)
            if t not in (0, 1):
                continue
            lx, ly = a["loc"][0], a["loc"][1]
            d = math.hypot(lx - ex, ly - ey)
            if d < 1.0:   # actors_data 에는 ego 차량 자신도 들어있다 (거리 ≈ 0) → 제외
                continue
            cur_d[aid] = d
            closing = (prev_d[aid] - d) / 0.1 if aid in prev_d else 0.0
            ttc = d / closing if closing > 0.1 else np.nan
            if d < best[t][0]:
                best[t] = (d, ttc)
            if aid not in seen:
                seen.add(aid)
                if t == 1 or t == 0:
                    new_d = d if np.isnan(new_d) else min(new_d, d)
        prev_d = cur_d
        cols["d_walker"][i], cols["ttc_walker"][i] = (best[1][0] if np.isfinite(best[1][0]) else np.nan), best[1][1]
        cols["d_vehicle"][i], cols["ttc_vehicle"][i] = (best[0][0] if np.isfinite(best[0][0]) else np.nan), best[0][1]
        cols["new_actor_d"][i] = new_d
    return cols


def build(cfg, c, nav_by_route, notice_by_route):
    rd = raw_dir(cfg, c["route"])
    meas = load_measurements(rd)
    n = len(meas)
    if n == 0:
        print("[skip] no measurements", c["route"]); return None
    rows = []
    for i, m in enumerate(meas):
        th = m["theta"] if m["theta"] == m["theta"] else 0.0
        R = rot(th)
        ex, ey = m["gps_x"], m["gps_y"]
        tp = R.T.dot(np.array([m["x_command"] - ex, m["y_command"] - ey]))
        wps = []
        for k in range(1, 6):
            j = min(i + 5 * k, n - 1)
            w = R.T.dot(np.array([meas[j]["gps_x"] - ex, meas[j]["gps_y"] - ey]))
            wps.extend([float(w[0]), float(w[1])])
        row = dict(frame=i, speed=float(m["speed"]), theta=float(th), x=float(m.get("x", ex)), y=float(m.get("y", ey)),
                   gps_x=float(ex), gps_y=float(ey), command=int(m.get("command", -1)),
                   is_junction=int(bool(m.get("is_junction", False))),
                   should_brake=int(m.get("should_brake", 0)), should_slow=int(m.get("should_slow", 0)),
                   tp_x=float(tp[0]), tp_y=float(tp[1]),
                   ped_present=int(len(m.get("is_pedestrian_present", [])) > 0),
                   bike_present=int(len(m.get("is_bike_present", [])) > 0),
                   veh_present=int(len(m.get("is_vehicle_present", [])) > 0),
                   jveh_present=int(len(m.get("is_junction_vehicle_present", [])) > 0),
                   red_present=int(len(m.get("is_red_light_present", [])) > 0))
        for k in range(5):
            row[f"wp_{k}x"], row[f"wp_{k}y"] = wps[2 * k], wps[2 * k + 1]
        rows.append(row)
    df = pd.DataFrame(rows)

    # 지시문 구간 — LMDrive 구간은 겹친다 (긴 "경로 유지 [x] m" 안에 짧은 "좌회전" 구간). 회전/차선변경/진출입(TURN_IDS)이
    # 항상 우선하고, 같은 우선순위끼리는 짧은 구간이 이긴다. (이전 "먼저 시작한 구간 우선" 규칙은 회전을 전부 덮어버렸음 — 2026-09-26)
    from vlmgate.instr import TURN_IDS
    nav_id = np.full(n, -1); nav_s = np.full(n, -1); nav_e = np.full(n, -1); nav_a = np.full(n, np.nan)
    segs = []
    for seg in nav_by_route.get(c["route"], []):
        s, e = int(seg["start_frame"]), int(seg["end_frame"])
        if "Turn" in seg["instruction"]:
            e = min(n - 1, e + 12)
        iid = int(seg["instruction_id"])
        segs.append((0 if iid in TURN_IDS else 1, -(e - s), s, e, iid, seg))   # 낮을수록 나중에 써서 최종 우선
    for _, _, s, e, iid, seg in sorted(segs, key=lambda x: (x[0], x[1]), reverse=True):  # follow(긴 것) 먼저 → turn(짧은 것) 마지막
        sl = slice(max(0, s), min(n, e + 1))
        nav_id[sl] = iid; nav_s[sl] = s; nav_e[sl] = e
        nav_a[sl] = np.nan
        if seg.get("instruction_args"):
            try: nav_a[sl] = float(seg["instruction_args"][0])
            except Exception: pass
    df["nav_id"], df["nav_start"], df["nav_end"], df["nav_arg0"] = nav_id, nav_s, nav_e, nav_a

    # notice / 사건 윈도우
    notice_id = np.full(n, -1); notice_frame = np.full(n, -1)
    ev_id = np.array([""] * n, dtype=object); ev_frame = np.full(n, -1); ev_t = np.full(n, np.nan)
    for nt in sorted(notice_by_route.get(c["route"], []), key=lambda x: x["frame_id"]):
        f, iid = int(nt["frame_id"]), int(nt["instruction_id"])
        if 0 <= f < n:
            notice_id[f], notice_frame[f] = iid, f
        tag = A_IDS.get(iid) or B_IDS.get(iid)
        if tag is None:
            continue
        for j in range(max(0, f - EV_PRE), min(n, f + EV_POST + 1)):
            if ev_frame[j] == -1 or abs(j - f) < abs(j - ev_frame[j]):
                ev_id[j], ev_frame[j], ev_t[j] = tag, f, j - f
    df["notice_id"], df["notice_frame"] = notice_id, notice_frame
    df["ev_id"], df["ev_frame"], df["ev_t"] = ev_id, ev_frame, ev_t

    for k, v in actor_features(rd, meas).items():
        df[k] = v
    df["town"], df["weather"], df["split"], df["chunk"] = c["town"], c["weather"], c["split"], os.path.basename(c["route"])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    idx = os.path.join(cfg["paths"]["data_root"], "index")
    nav_by_route, notice_by_route = {}, {}
    with open(os.path.join(idx, "navigation_instruction_list.txt")) as f:
        for line in f:
            if len(line) < 10: continue
            info = json.loads(line); nav_by_route.setdefault(info["route_path"].strip("/"), []).append(info)
    for r, lst in json.load(open(os.path.join(idx, "notice_instruction_list.json"))).items():
        notice_by_route[r.strip("/")] = lst

    os.makedirs(os.path.join(cfg["paths"]["data_root"], "frames"), exist_ok=True)
    for c in load_chunks(cfg):
        out = frames_path(cfg, c["route"])
        if os.path.exists(out) and not args.force:
            continue
        if not os.path.isdir(raw_dir(cfg, c["route"])):
            continue
        df = build(cfg, c, nav_by_route, notice_by_route)
        if df is None: continue
        df.to_parquet(out, index=False)
        nA = int((df["notice_id"].isin([50, 51])).sum())
        print(f"[ok] {c['route']}: {len(df)} frames, A급 notice {nA}, 사건윈도우 프레임 {int(df['ev_frame'].ge(0).sum())}, "
              f"actors_data {'있음' if np.isfinite(df['d_walker']).any() else '없음'}")


if __name__ == "__main__":
    main()

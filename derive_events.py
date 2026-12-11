#!/usr/bin/env python
"""actors_data 로 이상상황 사건을 종류별로 재유도 → events.csv

사건 종류 (etype)
  walker        : 보행자(tpe=1)가 15 m 이내에서 처음 등장
  two_wheeler   : 이륜차 — tpe=0 이지만 크기(box, CARLA half-extent)가 작음(길이<1.3, 폭<0.6) 이 15 m 이내 첫 등장
  car_junction  : 일반 차량 15 m 이내 첫 등장, 등장 ±1 s 에 교차로
  car_other     : 일반 차량 15 m 이내 첫 등장, 교차로 밖
  lead_brake    : 자차 앞 차선(전방 2~30 m, 횡 ±1.8 m)의 차량이 1 s 동안 ≥ 3 m/s 감속 (속도 ≥ 3 m/s 에서 시작),
                  자차 속도 ≥ 2 m/s. 새로 등장하지 않은 기존 차량의 '움직임 변화' 사건.
strict : 사건 후 3 s 안에 해당 액터와의 TTC ≤ 3 s

좌표: 03_build_frame_table.py 와 같이 measurements 의 x,y 와 actors 의 loc 를 같은 월드 좌표로 사용.
      자차 전방 방향은 theta 규약에 의존하지 않도록 자차 이동 벡터(0.5 s)로 추정.

출력: <out>/events.csv  (chunk, split, onset, etype, actor, onset_d, strict, ttc_min)
Usage (repo 루트, 계산 노드 권장)
  python derive_events.py --splits val,heldout,extra,heldout_plus,extra_long --workers 8
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

FPS = 10.0


def load_json_seq(d, n=None):
    out, i = [], 0
    while True:
        p = os.path.join(d, "%04d.json" % i)
        if not os.path.exists(p):
            break
        try:
            out.append(json.load(open(p)))
        except Exception:
            out.append(None)
        i += 1
        if n and i >= n:
            break
    return out


def load_actors(rd, n):
    ad, mf = os.path.join(rd, "actors_data"), os.path.join(rd, "measurements_full")
    if os.path.isdir(ad):
        return load_json_seq(ad, n)
    if os.path.isdir(mf):
        return [(m or {}).get("actors_data", {}) for m in load_json_seq(mf, n)]
    return [None] * n


def heading(xs, ys, i, last):
    j0, j1 = max(i - 3, 0), min(i + 3, len(xs) - 1)
    dx, dy = xs[j1] - xs[j0], ys[j1] - ys[j0]
    nrm = math.hypot(dx, dy)
    return (dx / nrm, dy / nrm) if nrm > 0.3 else last


def process(args):
    chunk, split, rd, a = args
    meas = load_json_seq(os.path.join(rd, "measurements"))
    n = len(meas)
    if n == 0:
        return None
    acts = load_actors(rd, n)
    xs = np.array([m.get("x", m.get("gps_x")) for m in meas], float)
    ys = np.array([m.get("y", m.get("gps_y")) for m in meas], float)
    spd = np.array([m.get("speed", 0.0) for m in meas], float)
    junc = np.array([bool(m.get("is_junction", False)) for m in meas])

    # 액터 궤적: aid -> {frame: (x, y, tpe, box)}
    tracks = {}
    for i, A in enumerate(acts):
        if not A:
            continue
        for aid, v in A.items():
            t = v.get("tpe", -1)
            if t not in (0, 1):
                continue
            lx, ly = v["loc"][0], v["loc"][1]
            if math.hypot(lx - xs[i], ly - ys[i]) < 1.0:   # 자차 자신
                continue
            tracks.setdefault(aid, {})[i] = (lx, ly, t, v.get("box", [np.nan, np.nan]))

    def ttc_series(aid, i0, i1):
        tr = tracks[aid]; best = np.inf
        for i in range(i0 + 1, min(i1, n - 1) + 1):
            if i in tr and (i - 1) in tr:
                d1 = math.hypot(tr[i][0] - xs[i], tr[i][1] - ys[i])
                d0 = math.hypot(tr[i - 1][0] - xs[i - 1], tr[i - 1][1] - ys[i - 1])
                cl = (d0 - d1) * FPS
                if cl > 0.1:
                    best = min(best, d1 / cl)
        return best

    ev = []
    # 1) 첫 등장형
    for aid, tr in tracks.items():
        i0 = min(tr)
        if i0 < a.min_onset_s * FPS:        # 녹화 시작 시점에 이미 있던 액터 → '등장' 아님
            continue
        x, y, t, box = tr[i0]
        d = math.hypot(x - xs[i0], y - ys[i0])
        if d > a.appear_d:
            continue
        if t == 1:
            et = "walker"
        elif box is not None and len(box) >= 2 and box[0] < a.tw_len and box[1] < a.tw_wid:
            et = "two_wheeler"
        else:
            lo, hi = max(i0 - int(FPS), 0), min(i0 + int(FPS), n - 1)
            et = "car_junction" if junc[lo:hi + 1].any() else "car_other"
        tt = ttc_series(aid, i0, i0 + int(a.post_s * FPS))
        ev.append(dict(chunk=chunk, split=split, onset=i0, etype=et, actor=aid, onset_d=round(d, 2),
                       strict=bool(tt <= a.strict_ttc), ttc_min=round(tt, 2) if np.isfinite(tt) else np.nan))

    # 2) 앞차 급감속
    hd = (1.0, 0.0)
    lead = np.full(n, None, dtype=object)
    for i in range(n):
        hd = heading(xs, ys, i, hd)
        best, bid = np.inf, None
        for aid, tr in tracks.items():
            if i not in tr or tr[i][2] != 0:
                continue
            rx, ry = tr[i][0] - xs[i], tr[i][1] - ys[i]
            fwd = rx * hd[0] + ry * hd[1]
            lat = -rx * hd[1] + ry * hd[0]
            if 2.0 < fwd < 30.0 and abs(lat) < 1.8 and fwd < best:
                best, bid = fwd, aid
        lead[i] = bid
    step = int(0.5 * FPS)
    last_on = -10 ** 9
    for i in range(max(int(FPS) + step, int(a.min_onset_s * FPS)), n):
        aid = lead[i]
        if aid is None or spd[i] < a.ego_min_speed:
            continue
        tr = tracks[aid]
        def sp(k):
            if k in tr and (k - step) in tr:
                return math.hypot(tr[k][0] - tr[k - step][0], tr[k][1] - tr[k - step][1]) / (step / FPS)
            return np.nan
        v_now, v_prev = sp(i), sp(i - int(FPS))
        if np.isfinite(v_now) and np.isfinite(v_prev) and v_prev >= a.lead_min_speed and v_prev - v_now >= a.brake_dv:
            if i - last_on > a.merge_s * FPS:
                tt = ttc_series(aid, i, i + int(a.post_s * FPS))
                ev.append(dict(chunk=chunk, split=split, onset=i, etype="lead_brake", actor=aid,
                               onset_d=round(math.hypot(tr[i][0] - xs[i], tr[i][1] - ys[i]), 2),
                               strict=bool(tt <= a.strict_ttc), ttc_min=round(tt, 2) if np.isfinite(tt) else np.nan))
            last_on = i

    # 같은 청크에서 merge_s 이내의 등장형 사건은 하나로 (보행자 > 이륜차 > 차량 우선)
    pri = {"walker": 0, "two_wheeler": 1, "lead_brake": 2, "car_junction": 3, "car_other": 4}
    ev = sorted(ev, key=lambda e: (e["onset"], pri[e["etype"]]))
    out, last = [], {}
    for e in ev:
        grp = "lead" if e["etype"] == "lead_brake" else "appear"
        if grp in last and e["onset"] - last[grp]["onset"] <= a.merge_s * FPS:
            if pri[e["etype"]] < pri[last[grp]["etype"]]:
                last[grp].update(etype=e["etype"], actor=e["actor"], onset_d=e["onset_d"])
            last[grp]["strict"] = last[grp]["strict"] or e["strict"]
            continue
        out.append(e); last[grp] = e
    rk = f"t{chunk.split('town')[1][:2]}_{int(round(xs[0] / 10.0))}_{int(round(ys[0] / 10.0))}"
    for e in out:
        e["route_key"] = rk
    return out, (chunk, rk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="val,heldout,extra,heldout_plus,extra_long,extra_long2,unseen_long")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    ap.add_argument("--out", default="runs/events_v2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--appear-d", type=float, default=15.0)
    ap.add_argument("--post-s", type=float, default=3.0)
    ap.add_argument("--merge-s", type=float, default=3.0)
    ap.add_argument("--strict-ttc", type=float, default=3.0)
    ap.add_argument("--tw-len", type=float, default=1.3, help="이륜차 판정 half-length 상한 (m)")
    ap.add_argument("--tw-wid", type=float, default=0.6, help="이륜차 판정 half-width 상한 (m)")
    ap.add_argument("--brake-dv", type=float, default=3.0, help="1 s 동안 앞차 속도 감소량 (m/s)")
    ap.add_argument("--lead-min-speed", type=float, default=3.0)
    ap.add_argument("--ego-min-speed", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="디버그: 청크 수 제한")
    ap.add_argument("--min-onset-s", type=float, default=5.0, help="청크 시작 N 초 안의 사건은 제외 (녹화 시작 = 가짜 첫 등장)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    chunks = json.load(open(os.path.join(a.data_root, "chunks.json")))
    sp = set(a.splits.split(","))
    todo = [(os.path.basename(c["route"].strip("/")), c["split"],
             os.path.join(a.data_root, "raw", os.path.basename(c["route"].strip("/"))), a)
            for c in chunks if c["split"] in sp]
    if a.limit:
        todo = todo[:a.limit]
    print(f"청크 {len(todo)}개 처리 (workers={a.workers})", flush=True)
    rows, routes = [], []
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(process, todo, chunksize=2)):
            if not res:
                continue
            r, ck = res
            rows += r
            routes.append(ck)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(todo)}", flush=True)
    ev = pd.DataFrame(rows)
    rt = pd.DataFrame(routes, columns=["chunk", "route_key"])
    rt.to_csv(os.path.join(a.out, "chunk_routes.csv"), index=False)
    print(f"[routes] 청크 {len(rt)}개 → 시작 위치 기준 경로 {rt.route_key.nunique()}개 (같은 경로를 날씨만 바꿔 녹화한 청크 묶음)")
    p = os.path.join(a.out, "events.csv")
    ev.to_csv(p, index=False)
    print(f"[done] {p}  사건 {len(ev)}")
    if len(ev):
        t = ev.groupby(["split", "etype"]).agg(events=("onset", "size"), strict=("strict", "sum"),
                                               chunks=("chunk", "nunique")).reset_index()
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()

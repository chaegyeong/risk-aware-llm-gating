#!/usr/bin/env python
"""AdaDrive Fig.7 스타일로 '게이트가 언제 켜졌나'를 사건과 함께 눈으로 확인하는 그림.

그림 A (timeline_<chunk>.png)
  - 한 청크의 시간축에 게이트 호출(call=1) 구간을 막대로, p_call 을 선으로 그림
  - 교차로 구간은 회색 음영, 사건 시점은 세로선(빨강=보행자, 파랑=차량, 실선=TTC≤3s 실제 위험)
  - 각 사건의 '가장 가까워진 순간' 전방 카메라 썸네일을 위쪽에 붙임
그림 B (strips_<split>.png)
  - 사건마다 한 줄: onset 기준 −2, 0, +1, +2, +3 초 전방 카메라 + 각 프레임의 p_call / call
  - 보행자 사건 N개, 차량 사건 M개를 위아래로 나란히 → 반응 차이를 직접 비교

원본 rgb_full 이 남아 있는 청크에서만 동작 (heldout_plus, extra_long 은 --purge-raw 전이라 남아 있음).

Usage (repo 루트)
  python event_timeline.py --frames runs/G_llm_plus2/frames_val.parquet --split extra_long
  python event_timeline.py --frames runs/G_llm_plus2/frames_val.parquet --split extra_long --chunk routes_town05_long_w0_...
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


# ----------------------------------------------------------------- 사건 (trust_eval.py 와 같은 정의)
def find_events(f, fps, appear_d=15.0, merge_s=3.0, post_s=3.0, strict_ttc=3.0):
    rows = []
    for ch, g in f.groupby("chunk"):
        g = g.sort_values("frame")
        fr = g["frame"].values
        on = fr[(g["new_actor_d"] <= appear_d).values]
        last = None
        for o in on:
            if last is not None and o - last <= merge_s * fps:
                last = o
                continue
            last = o
            rel = (fr - o) / fps
            near = g[(rel >= -0.5) & (rel <= 1.0)]
            win = g[(rel >= 0) & (rel <= post_s)]
            dw = np.nanmin(np.append(near["d_walker"].values, np.inf))
            etype = "walker" if dw <= appear_d + 5 else "vehicle"
            tt = np.fmin(win["ttc_walker"].values, win["ttc_vehicle"].values)
            strict = bool(np.any(tt <= strict_ttc))
            dcol = "d_walker" if etype == "walker" else "d_vehicle"
            dmin_row = win.loc[win[dcol].idxmin()] if win[dcol].notna().any() else win.iloc[0]
            rows.append(dict(chunk=ch, onset=int(o), etype=etype, strict=strict,
                             closest_frame=int(dmin_row["frame"]), dmin=float(dmin_row[dcol]),
                             ttc_min=float(np.nanmin(np.append(tt, np.inf))),
                             call_post=float(win["call"].mean()), pcall_post=float(win["p_call"].mean())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- 이미지
def front_view(raw_root, chunk, frame, view_index, n_views):
    for fr in (frame, frame - 1, frame + 1, frame - 2, frame + 2, frame - 3, frame + 3):
        p = os.path.join(raw_root, chunk, "rgb_full", "%04d.jpg" % fr)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            W, H = im.size
            h = H // n_views
            return np.asarray(im.crop((0, view_index * h, W, (view_index + 1) * h)))
    return None


def nearest_row(g, frame):
    i = (g["frame"] - frame).abs().idxmin()
    return g.loc[i]


# ----------------------------------------------------------------- 그림 A
def plot_timeline(f, ev, chunk, a, out):
    g = f[f.chunk == chunk].sort_values("frame")
    t0 = g["frame"].values[0]
    tt = (g["frame"].values - t0) / a.fps
    keep = (tt >= (a.tmin or 0)) & (tt <= (a.tmax if a.tmax else np.inf))
    g = g[keep]
    t0 = g["frame"].values[0]
    t = (g["frame"].values - t0) / a.fps
    e = ev[(ev.chunk == chunk) & ev.onset.between(g["frame"].min(), g["frame"].max())].sort_values("onset")

    fig = plt.figure(figsize=(min(max(12, t[-1] / 12), 28), 5.2))
    ax = fig.add_axes([0.05, 0.12, 0.93, 0.38])
    # 교차로 음영
    j = g["is_junction"].values.astype(bool)
    for s, en in runs(j):
        ax.axvspan(t[s], t[en - 1], color="0.9", zorder=0)
    # 호출 막대 (AdaDrive Fig.7 처럼)
    c = g["call"].values > 0.5
    for s, en in runs(c):
        ax.add_patch(plt.Rectangle((t[s], 0.02), max(t[en - 1] - t[s], 0.2), 0.12, color="#34495e", zorder=2))
    ax.plot(t, g["p_call"].values, color="#7f8c8d", lw=0.8, zorder=3, label="p_call")
    for r in e.itertuples():
        x = (r.onset - t0) / a.fps
        col = "#c0392b" if r.etype == "walker" else "#2e6fb7"
        ax.axvline(x, color=col, lw=1.6 if r.strict else 0.8, ls="-" if r.strict else "--", zorder=4)
        ax.axvspan(x, x + 3, color=col, alpha=0.08, zorder=1)
    ax.set_ylim(0, 1.02); ax.set_xlim(0, t[-1])
    ax.set_xlabel("time (s)"); ax.set_ylabel("p_call / call")
    ax.set_title(f"{chunk}   dark bars = gate CALL,  red = pedestrian event, blue = vehicle event "
                 f"(solid: TTC<=3s),  grey = junction", fontsize=9, loc="left")

    # 썸네일: 사건별 가장 가까워진 순간
    n = len(e)
    if n:
        w = min(0.9 / n, 0.16)
        for k, r in enumerate(e.itertuples()):
            img = front_view(a.raw_root, chunk, r.closest_frame, a.view_index, a.n_views)
            x = (r.closest_frame - t0) / a.fps
            xf = 0.05 + 0.93 * x / t[-1]
            left = min(max(xf - w / 2, 0.01), 0.99 - w)
            iax = fig.add_axes([left, 0.58, w, 0.34])
            if img is not None:
                iax.imshow(img)
            iax.set_xticks([]); iax.set_yticks([])
            col = "#c0392b" if r.etype == "walker" else "#2e6fb7"
            for sp in iax.spines.values():
                sp.set_color(col); sp.set_linewidth(2)
            iax.set_title(f"{'PED' if r.etype == 'walker' else 'VEH'} d={r.dmin:.1f}m TTC={r.ttc_min:.1f}s\n"
                          f"call(0~3s)={r.call_post:.2f}", fontsize=7, color=col)
            fig.add_artist(matplotlib.lines.Line2D([xf, 0.05 + 0.93 * x / t[-1]], [0.50, 0.58],
                                                   color=col, lw=0.6))
    p = os.path.join(out, f"timeline_{chunk}.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i)); s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


# ----------------------------------------------------------------- 그림 B
def plot_strips(f, ev, a, out, tag):
    offs = [float(x) for x in a.offsets.split(",")]
    sel = []
    for et, n in (("walker", a.n_walker), ("vehicle", a.n_vehicle)):
        pool = ev[(ev.etype == et) & (ev.strict | (not a.strict_only))]
        pool = pool.sample(min(n, len(pool)), random_state=a.seed) if len(pool) else pool
        sel.append(pool)
    sel = pd.concat(sel)
    if not len(sel):
        print("[strips] 사건 없음"); return None
    fig, axes = plt.subplots(len(sel), len(offs), figsize=(2.3 * len(offs), 1.75 * len(sel)), squeeze=False)
    for i, r in enumerate(sel.itertuples()):
        g = f[f.chunk == r.chunk].sort_values("frame")
        col = "#c0392b" if r.etype == "walker" else "#2e6fb7"
        for j, o in enumerate(offs):
            fr = int(r.onset + o * a.fps)
            row = nearest_row(g, fr)
            img = front_view(a.raw_root, r.chunk, int(row["frame"]), a.view_index, a.n_views)
            ax = axes[i, j]
            if img is not None:
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "no image", ha="center", va="center", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
            called = row["call"] > 0.5
            for sp in ax.spines.values():
                sp.set_color("#27ae60" if called else "#bdc3c7"); sp.set_linewidth(3 if called else 1)
            d = row["d_walker"] if r.etype == "walker" else row["d_vehicle"]
            dv = row["delta_value"] if "delta_value" in row else np.nan
            dtxt = f"  d={d:.0f}m" if np.isfinite(d) else ""
            ax.set_title(f"{o:+.0f}s p={row['p_call']:.2f}{' CALL' if called else ''}{dtxt}\n"
                         f"Δv={dv:+.3f} ({'LLM helps' if dv > 0 else 'LLM hurts'})",
                         fontsize=6.5, color="#27ae60" if called else "0.3")
            if j == 0:
                ax.set_ylabel(f"{'PED' if r.etype == 'walker' else 'VEH'}\n{r.chunk[-14:]}", fontsize=7, color=col)
    fig.suptitle(f"{tag}: onset = actor first appears <=15 m.  green frame = gate CALL.  "
                 f"{'TTC<=3s events only' if a.strict_only else 'all events'}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(out, f"strips_{tag}.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--split", default="extra_long")
    ap.add_argument("--chunk", help="그림 A 청크. 없으면 실제 위험 보행자 사건이 가장 많은 청크 자동 선택")
    ap.add_argument("--raw-root", default=os.path.join(os.environ.get("DATA_ROOT", "data"), "raw"))
    ap.add_argument("--out", default="runs/figs_events")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--view-index", type=int, default=0, help="rgb_full 세로 스택에서 전방 카메라 위치 (0=맨 위)")
    ap.add_argument("--n-views", type=int, default=4)
    ap.add_argument("--offsets", default="-2,0,1,2,3")
    ap.add_argument("--n-walker", type=int, default=6)
    ap.add_argument("--n-vehicle", type=int, default=4)
    ap.add_argument("--strict-only", action="store_true", help="TTC<=3s 사건만 그림 B 에 사용")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tmin", type=float, default=None, help="그림 A 시간 구간 시작(초)")
    ap.add_argument("--tmax", type=float, default=None, help="그림 A 시간 구간 끝(초)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    f = pd.concat([pd.read_parquet(p) for p in a.frames], ignore_index=True)
    f = f[f.split == a.split].drop_duplicates(["chunk", "frame"])
    if not len(f):
        raise SystemExit(f"split {a.split} 프레임 없음")
    ev = find_events(f, a.fps)
    ev.to_csv(os.path.join(a.out, f"events_{a.split}.csv"), index=False)
    print(f"[events] {a.split}: {len(ev)}개 — 보행자 {int((ev.etype=='walker').sum())} "
          f"(TTC<=3s {int(((ev.etype=='walker') & ev.strict).sum())}), 차량 {int((ev.etype=='vehicle').sum())}")
    print(ev.groupby("etype")[["call_post", "pcall_post"]].mean().round(3))

    chunk = a.chunk
    if not chunk:
        sc = ev.assign(w=(ev.etype == "walker") & ev.strict, v=ev.etype == "vehicle").groupby("chunk")[["w", "v"]].sum()
        chunk = (sc["w"] * 10 + sc["v"].clip(upper=3)).idxmax()
    # 원본 이미지 존재 확인
    if not os.path.isdir(os.path.join(a.raw_root, chunk, "rgb_full")):
        print(f"[warn] {a.raw_root}/{chunk}/rgb_full 없음 → 썸네일이 비게 됨 (원본이 purge 됐는지 확인)")
    print("[A]", plot_timeline(f, ev, chunk, a, a.out))
    print("[B]", plot_strips(f, ev, a, a.out, a.split))


if __name__ == "__main__":
    main()

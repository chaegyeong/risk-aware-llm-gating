#!/usr/bin/env python
"""사건 순간에 LLM 을 부르는 게 실제로 이득인가? — Δ_v 절대값 기준.

Δ_v (delta_value) = L(θ≡0 롤아웃) − L(θ≡1 롤아웃)   [open-loop L1, m]
  > 0 : LLM 을 부르면 궤적 오차가 줄어듦(이득),  < 0 : 손해
  ※ '이득'은 expert 궤적에 더 가까워진다는 뜻이지 안전성 자체가 아님

출력 (runs/event_utility/)
  table.csv / report.md : split × 사건종류 별
      사건 수, 사건 후 0~3 s 호출률, Δ_v 평균 [청크 bootstrap 95 % CI], Δ_v>0 비율,
      '놓친 이득'(Δ_v>0 인데 안 부름) 비율, '헛호출'(Δ_v<0 인데 부름) 비율,
      같은 split 비사건 프레임의 Δ_v 평균(기준선)
  profile.png : 사건 −3 ~ +3 s 동안 호출률과 Δ_v 평균 (보행자 vs 차량)

Usage (repo 루트)
  python event_utility.py --frames runs/G_llm_ext/frames_val.parquet runs/G_llm_plus2/frames_val.parquet --strict-only
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from event_timeline import find_events  # noqa: E402


def boot_mean(values, groups, n_boot=1000, seed=0):
    values, groups = np.asarray(values, float), np.asarray(groups)
    ug = np.unique(groups)
    if len(ug) < 2:
        return (np.nan, np.nan)
    sums = np.array([values[groups == g].sum() for g in ug])
    cnts = np.array([(groups == g).sum() for g in ug])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ug), len(ug))
        bs.append(sums[k].sum() / max(cnts[k].sum(), 1))
    return tuple(np.percentile(bs, [2.5, 97.5]))


def fmt(x):
    return "nan" if not np.isfinite(x) else f"{x:+.4f}" if abs(x) < 1 else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", default="runs/event_utility")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--post-s", type=float, default=3.0)
    ap.add_argument("--buffer-s", type=float, default=5.0)
    ap.add_argument("--strict-only", action="store_true", help="TTC<=3s 사건만")
    ap.add_argument("--min-chunks", type=int, default=5)
    ap.add_argument("--events-csv", help="derive_events.py 출력 사용 (사건 종류 확장)")
    ap.add_argument("--skip-start-s", type=float, default=0.0, help="각 청크 시작 N 초 제외")
    ap.add_argument("--cluster-map", help="chunk→route_key CSV (같은 경로 청크를 한 클러스터로)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    f = pd.concat([pd.read_parquet(p) for p in a.frames], ignore_index=True).drop_duplicates(["chunk", "frame"])
    if a.skip_start_s > 0:
        f = f[f["frame"] >= a.skip_start_s * a.fps]
    f = f.sort_values(["chunk", "frame"]).reset_index(drop=True)
    f["cluster"] = f["chunk"]
    if a.cluster_map:
        cm = pd.read_csv(a.cluster_map)
        f["cluster"] = f["chunk"].map(dict(zip(cm["chunk"], cm["route_key"]))).fillna(f["chunk"])
    if a.events_csv:
        ev = pd.read_csv(a.events_csv)
        ev = ev[ev["chunk"].isin(set(f["chunk"]))].drop(columns=["split"], errors="ignore")
    else:
        ev = find_events(f, a.fps, post_s=a.post_s)
    all_ev = ev.copy()
    if a.strict_only:
        ev = ev[ev.strict]
    ev = ev.merge(f[["chunk", "split"]].drop_duplicates("chunk"), on="chunk")

    # 프레임에 사건 상대시간 부여 (가장 가까운 사건)
    f["rel"] = np.nan; f["etype"] = None; f["eid"] = -1
    near = np.zeros(len(f), bool)
    idx_by = f.groupby("chunk").indices
    for i, r in enumerate(ev.itertuples()):
        idx = idx_by[r.chunk]
        rel = (f["frame"].values[idx] - r.onset) / a.fps
        near[idx[np.abs(rel) <= a.buffer_s]] = True
        win = (rel >= -3) & (rel <= a.post_s)
        cur = f["rel"].values[idx]
        upd = win & (np.isnan(cur) | (np.abs(rel) < np.abs(cur)))
        f.loc[f.index[idx[upd]], "rel"] = rel[upd]
        f.loc[f.index[idx[upd]], "etype"] = r.etype
        f.loc[f.index[idx[upd]], "eid"] = i
    all_on = f["new_actor_d"] <= 15   # 엄격 모드에서 버린 사건 주변도 기준선에서 제외
    for ch, idx in idx_by.items():
        fr = f["frame"].values[idx]
        onsets = list(fr[all_on.values[idx]]) + list(all_ev.loc[all_ev.chunk == ch, "onset"])
        for o in onsets:
            near[idx[np.abs((fr - o) / a.fps) <= a.buffer_s]] = True

    post = f[f["rel"].between(0, a.post_s)]
    base = f[~near]
    rows = []
    for (sp, et), g in post.groupby(["split", "etype"]):
        b = base[base.split == sp]
        called = g["call"] > 0.5
        lo, hi = boot_mean(g["delta_value"], g["cluster"])
        rows.append({
            "split": sp, "etype": et, "events": g["eid"].nunique(), "chunks": g["cluster"].nunique(),
            "call_rate": g["call"].mean(), "base_call_rate": b["call"].mean(),
            "dv_mean": g["delta_value"].mean(), "dv_lo": lo, "dv_hi": hi,
            "base_dv_mean": b["delta_value"].mean(),
            "frac_dv_pos": (g["delta_value"] > 0).mean(),
            "dv_if_called": g.loc[called, "delta_value"].mean(),
            "dv_if_not_called": g.loc[~called, "delta_value"].mean(),
            "missed_gain": ((g["delta_value"] > 0) & ~called).mean(),     # 이득인데 안 부름
            "wasted_call": ((g["delta_value"] < 0) & called).mean(),      # 손해인데 부름
        })
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "table.csv"), index=False)

    def verdict(r):
        if r["chunks"] < a.min_chunks:
            return "표본 부족"
        if r["dv_lo"] > 0:
            return "LLM 이득"
        if r["dv_hi"] < 0:
            return "LLM 손해"
        return "이득·손해 불분명"

    lines = ["# 사건 순간 LLM 호출의 실제 이득 (Δ_v 절대값, 사건 후 0~%.0f s)" % a.post_s, "",
             f"사건: {'TTC<=3s 만' if a.strict_only else '전체'} — {len(ev)}개. Δ_v 단위 m (open-loop L1).", "",
             "| split | 종류 | 사건(청크) | 호출률 (기준선) | Δ_v 평균 [95% CI] | 기준선 Δ_v | Δ_v>0 비율 | 부름 시 Δ_v | 안 부름 시 Δ_v | 놓친 이득 | 헛호출 | 판정 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.to_dict("records"):
        lines.append(f"| {r['split']} | {r['etype']} | {r['events']} ({r['chunks']}) | {r['call_rate']:.2f} ({r['base_call_rate']:.2f}) "
                     f"| {fmt(r['dv_mean'])} [{fmt(r['dv_lo'])}, {fmt(r['dv_hi'])}] | {fmt(r['base_dv_mean'])} "
                     f"| {r['frac_dv_pos']:.2f} | {fmt(r['dv_if_called'])} | {fmt(r['dv_if_not_called'])} "
                     f"| {r['missed_gain']:.2f} | {r['wasted_call']:.2f} | {verdict(r)} |")
    lines += ["", "- 놓친 이득: 사건 후 프레임 중 Δ_v>0 인데 게이트가 안 부른 비율",
              "- 헛호출: Δ_v<0 인데 부른 비율", "- 판정은 Δ_v 평균의 95 % CI 가 0 을 넘는지 기준"]
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # 시간 프로파일 그림
    w = f[f["rel"].notna()].copy()
    w["tb"] = (np.floor(w["rel"] * 2) / 2)          # 0.5 s 구간
    splits = [s for s in ["extra_long", "extra_long2", "unseen_long", "val", "heldout_plus", "heldout", "extra"] if s in set(w.split)]
    fig, axes = plt.subplots(2, len(splits), figsize=(3.4 * len(splits), 5.2), squeeze=False, sharex=True)
    for j, sp in enumerate(splits):
        for et, col in (("walker", "#c0392b"), ("vehicle", "#2e6fb7"), ("two_wheeler", "#e67e22"),
                        ("car_junction", "#1f4e8c"), ("car_other", "#5dade2"), ("lead_brake", "#8e44ad")):
            g = w[(w.split == sp) & (w.etype == et)]
            if g["eid"].nunique() < 3:
                continue
            m = g.groupby("tb")[["call", "delta_value"]].mean()
            n = g["eid"].nunique()
            axes[0, j].plot(m.index, m["call"], color=col, marker=".", label=f"{et} (n={n})")
            axes[1, j].plot(m.index, m["delta_value"], color=col, marker=".")
        b = base[base.split == sp]
        axes[0, j].axhline(b["call"].mean(), color="0.5", ls=":", lw=1)
        axes[1, j].axhline(0, color="k", lw=0.8)
        axes[1, j].axhline(b["delta_value"].mean(), color="0.5", ls=":", lw=1)
        for ax in axes[:, j]:
            ax.axvline(0, color="k", lw=0.6, ls="--")
        axes[0, j].set_title(sp, fontsize=9)
        axes[0, j].legend(fontsize=7)
        axes[1, j].set_xlabel("time from first appearance (s)")
    axes[0, 0].set_ylabel("gate call rate")
    axes[1, 0].set_ylabel("Δ_v  (>0: LLM helps)")
    fig.suptitle("Gate calls vs. actual LLM benefit around events (dotted = non-event baseline)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(a.out, "profile.png")
    fig.savefig(p, dpi=130)
    print("[fig]", p)


if __name__ == "__main__":
    main()

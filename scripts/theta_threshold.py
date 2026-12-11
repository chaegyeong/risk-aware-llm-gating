#!/usr/bin/env python
"""eval_v2 결과에서 목표 호출률에 맞는 θ 문턱 계산 (closed-loop --theta-thr 용).
python scripts/theta_threshold.py runs/A2_sum_eval_heldout_snap --rates 0.1,0.25,0.28,0.5"""
import argparse, glob
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("eval_dir"); ap.add_argument("--rates", default="0.1,0.25,0.28,0.5")
a = ap.parse_args()
f = pd.concat([pd.read_parquet(p) for p in glob.glob(a.eval_dir.rstrip("/") + "/*.parquet")], ignore_index=True)
th, fast, llm = f.p_call.values, f.L_out_fast.values, f.L_out_llm.values
print(f"{len(f):,} frames, θ 분위수 50/90/99 = {np.round(np.quantile(th, [.5, .9, .99]), 5).tolist()}, 고유값 {len(np.unique(th)):,}")
for r in [float(x) for x in a.rates.split(",")]:
    t = float(np.quantile(th, 1 - r)); m = th > t
    print(f"목표 {r:.2f}: --theta-thr {t:.6g}  → 실제 호출률 {m.mean():.3f}, L1 {np.where(m, llm, fast).mean():.4f}")

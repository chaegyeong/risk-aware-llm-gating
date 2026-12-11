"""종방향/횡방향 승률. python llm_win_axis.py <parquet>"""
import sys, numpy as np, pandas as pd
exec(open("event_tables.py").read().split("call = df")[0])
for ax in ("lon", "lat"):
    d = (df[f"L_fast_{ax}"] - df[f"L_llm_{ax}"]).values
    print(f"\n== {ax}  (승률 = LLM 경로의 {'전방' if ax=='lon' else '횡'} 오차 < fast)")
    for name, lab in ev.items():
        m = (lab == "mid").values; x = d[m]
        if len(x): print(f"{name:22s} {len(x):7d} | 승률 {(x>0).mean()*100:5.1f}%  Δ중앙 {np.median(x):+.4f}")
    print(f"{'전체':22s} {len(d):7d} | 승률 {(d>0).mean()*100:5.1f}%")
    if "should_brake" in df:
        m = df["should_brake"].fillna(False).astype(bool).values; print(f"{'should_brake':22s} {m.sum():7d} | 승률 {(d[m]>0).mean()*100:5.1f}%")

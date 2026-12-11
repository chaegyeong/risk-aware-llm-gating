#!/usr/bin/env python
"""위험 사건 안/밖에서 LLM 이 fast 를 이기는 비율과 Δ 분포. python llm_win.py <parquet>"""
import sys, numpy as np, pandas as pd
exec(open("event_tables.py").read().split("call = df")[0])   # df, ev(라벨) 재사용
d = (df["L_fast"] - df["L_llm"]).values     # >0 이면 LLM 승
def row(name, m):
    x = d[m]; n = len(x)
    if n == 0: return
    big = (x > 0.02).mean()*100            # 확실한 승 (d 기준 0.021 근처)
    bad = (x < -0.02).mean()*100           # 확실한 패
    print(f"{name:22s} {n:7d} | 승률 {(x>0).mean()*100:5.1f}%  큰승 {big:4.1f}%  큰패 {bad:4.1f}% | "
          f"Δ중앙 {np.median(x):+.4f}  p25 {np.percentile(x,25):+.4f}  p75 {np.percentile(x,75):+.4f}")
print(f"{'구간':22s} {'n':>7s} | LLM 이 fast 를 이기는 비율 (L_fast−L_llm>0) | Δ 분포")
for name, lab in ev.items():
    row(name+" [안]", (lab=="mid").values)
row("전체", np.ones(len(df), bool))
# 브레이크 필요 순간 (should_brake 라벨)
if "should_brake" in df: row("should_brake", df["should_brake"].fillna(False).astype(bool).values)
# 위험 사건에서 LLM 이 이기는 프레임의 특성: 속도·거리
m = np.zeros(len(df), bool)
for k in ("보행자 접근 (TTC≤3s)", "차량 접근 (TTC≤3s)", "보행자 끼어들기"):
    if k in ev: m |= (ev[k]=="mid").values
w = m & (d > 0.02); l = m & (d < -0.02)
print(f"\n위험 사건 안: LLM 큰승 {w.sum()} 프레임 / 큰패 {l.sum()} 프레임")
for nm, mm in (("큰승", w), ("큰패", l)):
    if mm.sum(): print(f"  {nm}: 속도 {df.speed[mm].mean():.2f}  d_walker {df.d_walker[mm].median():.1f}  d_vehicle {df.d_vehicle[mm].median():.1f}  교차로 {df.is_junction[mm].mean()*100:.0f}%")

#!/usr/bin/env python
"""closed-loop steps_*.jsonl 에서 호출 위치 분석. python call_where.py runs/cl/C0d_short_learned_r*"""
import sys, json, glob, numpy as np, pandas as pd
rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/steps_*.jsonl")):
        df = pd.DataFrame([json.loads(l) for l in open(f)])
        if len(df) < 50: continue
        df["call"] = df["learned"] > 0.5
        df["risk"] = df["ttc"] <= 3.0
        chg = (df["inst"] != df["inst"].shift()).values; chg[0] = False
        t = df["t"].values; near = np.zeros(len(df), bool)
        for i in np.where(chg)[0]: near |= (t >= t[i]) & (t <= t[i] + 3.0)   # 지시 변경 후 3 s
        df["after_inst"] = near
        df["seg"] = np.where(df["risk"], "위험(TTC≤3)", np.where(df["after_inst"], "지시변경+3s", "기타"))
        df["run"] = d.split("/")[-1]; rows.append(df)
df = pd.concat(rows)
print(f"프레임 {len(df):,}  호출률 {df.call.mean()*100:.1f}%\n")
g = df.groupby("seg")
out = pd.DataFrame({"프레임비중%": g.size()/len(df)*100, "구간내호출률%": g.call.mean()*100,
                    "전체호출중비중%": g.call.sum()/df.call.sum()*100, "평균θ": g.p_call.mean()})
print(out.round(1).to_string())
# 위험 구간: 호출/비호출 시 제동·속도
r = df[df.risk]
print(f"\n위험 구간 {len(r):,} 프레임: 호출 시 brake {r[r.call].brake.mean():.2f} 속도 {r[r.call].speed.mean():.2f} | "
      f"비호출 시 brake {r[~r.call].brake.mean():.2f} 속도 {r[~r.call].speed.mean():.2f}")
# 오도 지시 구간 호출률
if "mislead" in df: print(f"오도 지시 구간 호출률 {df[df.mislead].call.mean()*100:.1f}% vs 정상 {df[~df.mislead].call.mean()*100:.1f}%")

#!/usr/bin/env python
"""v4 결과 요약: runs/te_v4_* (게이트 반응), runs/eu_v4_* (Δ_v 이득) 를 한 화면에.
Usage: python summarize_v4.py  → 출력 + runs/v4_summary.md
"""
import os

import numpy as np
import pandas as pd

KEYS = ["s0", "s1", "s2", "s3", "s4", "p1", "p2"]
out = []


def p(s=""):
    print(s); out.append(s)


def f3(x):
    return "nan" if pd.isna(x) else f"{x:+.3f}"


# 1) 게이트 반응 d_call (사건 − 매칭 대조)
rows = []
for k in KEYS:
    fp = f"runs/te_v4_{k}/2a_matched.csv"
    if not os.path.exists(fp):
        continue
    t = pd.read_csv(fp)
    for _, r in t.iterrows():
        w = str(r["window"])
        if (w.startswith(("pre (", "post (0~3")) or "etype=" in w) and r.get("chunks", 0) >= 5:
            rows.append(dict(run=k, window=w, events=r.get("events"), clusters=r.get("chunks"),
                             d_call=r.get("d_call"), lo=r.get("d_call_lo"), hi=r.get("d_call_hi")))
g = pd.DataFrame(rows)
p("# v4 요약\n\n## 1. 게이트 반응 d_call [95% CI]  (s0~s4 = 게이트 seed, p1·p2 = planner seed1·2)\n")
if len(g):
    g["cell"] = g.apply(lambda r: f"{f3(r.d_call)} [{f3(r.lo)}, {f3(r.hi)}]", axis=1)
    piv = g.pivot_table(index="window", columns="run", values="cell", aggfunc="first")
    n = g[g.run == "s0"].set_index("window")[["events", "clusters"]]
    p(piv.join(n).to_string())
    p("\n### seed 0~4 일관성 (게이트만 다름)")
    s = g[g.run.isin(KEYS[:5])]
    for w, d in s.groupby("window"):
        sig = int(((d.lo > 0) | (d.hi < 0)).sum())
        p(f"  {w:45s} 평균 {d.d_call.mean():+.3f}  범위 [{d.d_call.min():+.3f}, {d.d_call.max():+.3f}]  "
          f"CI가 0 제외 {sig}/{len(d)}")

# 2) Δ_v 이득·놓친 이득
p("\n## 2. LLM 이득 Δ_v (사건 후 0~3 s, 엄격)\n")
rows = []
for k in KEYS:
    fp = f"runs/eu_v4_{k}/table.csv"
    if os.path.exists(fp):
        t = pd.read_csv(fp); t["run"] = k; rows.append(t)
if rows:
    e = pd.concat(rows)
    e = e[e.chunks >= 5]
    e["dv"] = e.apply(lambda r: f"{r.dv_mean:+.4f} [{r.dv_lo:+.4f}, {r.dv_hi:+.4f}]", axis=1)
    p("### planner 비교 (s0 = P_llm, p1 = P_llm_s1)")
    pv = e[e.run.isin(["s0", "p1", "p2"])].pivot_table(index=["split", "etype"], columns="run", values="dv", aggfunc="first")
    ev = e[e.run == "s0"].set_index(["split", "etype"])[["events", "chunks"]]
    p(pv.join(ev).to_string())
    p("\n### 사건 vs 비사건 기준선 (Δ_v 평균, 이득 프레임 비율)")
    e["vs"] = e.apply(lambda r: f"{r.dv_mean:+.4f} vs {r.base_dv_mean:+.4f} | pos {r.frac_dv_pos:.2f}", axis=1)
    p(e[e.run.isin(["s0", "p1", "p2"])].pivot_table(index=["split", "etype"], columns="run", values="vs", aggfunc="first").to_string())
    p("\n### 호출률 / 놓친 이득 (seed별)")
    e["cm"] = e.apply(lambda r: f"{r.call_rate:.2f}({r.base_call_rate:.2f}) m{r.missed_gain:.2f}", axis=1)
    p(e.pivot_table(index=["split", "etype"], columns="run", values="cm", aggfunc="first").to_string())

# 3) probe
p("\n## 3. probe (s0, p1)\n")
for k in ["s0", "p1", "p2"]:
    fp = f"runs/te_v4_{k}/3_gain.csv"
    if os.path.exists(fp):
        p(f"[{k}]\n" + pd.read_csv(fp).round(4).to_string(index=False))
open("runs/v4_summary.md", "w").write("\n".join(out) + "\n")
print("\n→ runs/v4_summary.md")

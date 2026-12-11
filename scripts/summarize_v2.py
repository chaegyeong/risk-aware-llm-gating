#!/usr/bin/env python
"""eval_v2 결과 요약: 모드별 L1, 호출률, LLM 이득 회수율, 고정 간격 대비 비교 (논문 Fig.5b 의 open-loop 판).
python scripts/summarize_v2.py runs/A1_base_eval_heldout [더 많은 폴더]"""
import sys, glob
import pandas as pd
for d in sys.argv[1:]:
    f = pd.concat([pd.read_parquet(p) for p in glob.glob(f"{d}/*.parquet")], ignore_index=True)
    fx = sorted(c for c in f.columns if c.startswith("L_out_fixed"))
    m = {c: f[c].mean() for c in ["L_out_fast", "L_out_learned", "L_out_llm"] + fx}
    gain = (m["L_out_fast"] - m["L_out_learned"]) / max(1e-9, m["L_out_fast"] - m["L_out_llm"])
    print(f"== {d}  frames {len(f):,}  chunks {f.chunk.nunique()}")
    print(f"  L1  fast {m['L_out_fast']:.4f} | learned {m['L_out_learned']:.4f} (call {f.call.mean():.3f}, θ {f.p_call.mean():.3f}) | llm {m['L_out_llm']:.4f}")
    print(f"  LLM 이득 회수율 {gain:.0%}   |  Δ>0 비율 {(f.delta_marginal > 0).mean():.3f}  Δ 중앙값 {f.delta_marginal.median():.4f}")
    for c in fx:
        print(f"  고정 간격 {c[11:]:>5}: {m[c]:.4f}")
    if "split" in f:
        print(f.groupby("split")[["L_out_fast", "L_out_learned", "L_out_llm", "call"]].mean().round(4).to_string())

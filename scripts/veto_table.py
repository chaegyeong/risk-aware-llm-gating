"""세 모드 + 게이트+veto 표 (정상 / 오도). python scripts/veto_table.py"""
import os, pandas as pd
rows = []
for cond, fname in [("정상", "frames_val.parquet"), ("오도", "frames_val_misleading.parquet")]:
    for run, label in [("G_llm_veto", "게이트 (veto 없음)"), ("G_llm_vetoA", "게이트 + veto A"), ("G_llm_vetoB", "게이트 + veto B"), ("G_llm_vetoAB", "게이트 + veto A+B")]:
        p = f"runs/{run}/{fname}"
        if not os.path.exists(p): continue
        d = pd.read_parquet(p); f, l, m = d.L_out_fast.mean(), d.L_out_learned.mean(), d.L_out_llm.mean()
        rows.append(dict(조건=cond, 모델=label, 호출률=round(d.call.mean(), 3), veto율=round(d.get("veto", pd.Series([0])).mean(), 3),
                         LLM0=round(f, 4), 게이트=round(l, 4), LLM100=round(m, 4),
                         회수율=f"{(f - l) / (f - m) * 100:.0f} %" if f != m else "-", 회전_게이트=round(d[d.nav_id.isin(range(0, 34)) | d.nav_id.isin(range(46, 50))].L_out_learned.mean(), 4)))
print(pd.DataFrame(rows).to_string(index=False))

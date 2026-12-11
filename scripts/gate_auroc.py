"""게이트 신뢰성 AUROC: θ 가 (a) LLM 이득 프레임, (b) 사건창, (c) 물리적 위험 을 얼마나 구분하는가.
python scripts/gate_auroc.py runs/B0_allt_eval_offval_last_all.parquet [더 많은 parquet]"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0 or (~y).sum() == 0: return float("nan"), float("nan"), int(y.sum())
    return roc_auc_score(y, s), average_precision_score(y, s), int(y.sum())
for p in sys.argv[1:]:
    f = pd.read_parquet(p); d = float(f["margin_d"].iloc[0]) if "margin_d" in f else 0.03
    th = f["p_call"].values
    labels = {
        "LLM이득 (Δ>d/2)": f["delta"].values > d / 2,
        "사건창 (notice ±)": f["ev_t"].notna().values if "ev_t" in f else None,
        "위험 TTC≤3s": (f[["ttc_walker", "ttc_vehicle"]].min(axis=1) <= 3).values if "ttc_vehicle" in f else None,
        "첫 등장 ≤15m": (f["new_actor_d"] <= 15).values if "new_actor_d" in f else None,
    }
    ttc = -f[["ttc_walker", "ttc_vehicle"]].min(axis=1).fillna(1e9).values   # 작을수록 위험 → 점수는 -TTC
    scores = {"learned θ": th, "TTC 규칙": ttc, "random": np.random.default_rng(0).random(len(f))}
    print(f"== {p}  ({len(f):,} 프레임)")
    print(f"  {'라벨':18s} {'양성':>7s} | " + " | ".join(f"{k:>12s} AUROC / AP" for k in scores))
    for name, y in labels.items():
        if y is None: continue
        row = []
        for k, s in scores.items():
            a, ap, n = auc(y, s); row.append(f"{a:5.3f} / {ap:5.3f}" if a == a else "   nan   ")
        print(f"  {name:18s} {int(np.nansum(y)):7,d} | " + " | ".join(f"{r:>22s}" for r in row))

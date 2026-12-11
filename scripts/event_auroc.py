"""사건 종류별 게이트 반응: AUROC/AP, 전·중·후 호출률, 사건 구간 LLM 이득.
python scripts/event_auroc.py runs/B0_allt_eval_offval_last_all.parquet [더]"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
PRE, POST = 10, 15   # 사건 프레임 기준 (5 Hz 샘플 → 2 s 전, 3 s 후)
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    return (roc_auc_score(y, s), average_precision_score(y, s)) if 0 < y.sum() < len(y) else (np.nan, np.nan)
for p in sys.argv[1:]:
    f = pd.read_parquet(p); d = float(f["margin_d"].iloc[0]) if "margin_d" in f else 0.03
    f = f.sort_values(["chunk", "frame"]).reset_index(drop=True)
    th, call, dl = f["p_call"].values, f["call"].values, f["delta"].values
    ev = f["ev_t"].notna() & (f["ev_t"] >= -PRE) & (f["ev_t"] <= POST)
    # 급감속: 같은 청크 안에서 5 샘플(1 s) 뒤 속도가 2 m/s 이상 감소
    sp = f.groupby("chunk")["speed"].shift(-5) - f["speed"]
    decel = (sp <= -2.0).fillna(False).values
    kinds = {
        "보행자 끼어들기": (ev & (f["ev_id"] == "ped")).values,
        "자전거 출현": (ev & (f["ev_id"] == "bike")).values,
        "신호위반 차량": (ev & f["ev_id"].isin(["redveh_left", "redveh_ahead"])).values,
        "급감속 (속도 −2 m/s /1 s)": decel,
        "보행자 접근 TTC≤3s": (f["ttc_walker"] <= 3).fillna(False).values if "ttc_walker" in f else None,
        "차량 접근 TTC≤3s": (f["ttc_vehicle"] <= 3).fillna(False).values if "ttc_vehicle" in f else None,
        "교차로 (대조)": (f["is_junction"] == 1).values if "is_junction" in f else None,
    }
    base_call, base_dl = call.mean(), dl.mean()
    print(f"== {p}  ({len(f):,} 프레임, 전체 호출률 {base_call:.3f}, 전체 Δ {base_dl:.4f})")
    print(f"  {'사건':24s} {'양성':>7s}  {'AUROC':>6s} {'AP':>6s} | {'호출 전/중/후':>18s} | {'Δ 사건':>8s} {'Δ 밖':>8s} | 대조 AUROC(TTC규칙)")
    ttc = -f[["ttc_walker", "ttc_vehicle"]].min(axis=1).fillna(1e9).values
    for name, y in kinds.items():
        if y is None or y.sum() == 0: continue
        a, ap = auc(y, th); at, _ = auc(y, ttc)
        if name.endswith("(대조)") or "TTC" in name or "급감속" in name:
            timing = f"{'—':>18s}"
        else:
            t = f["ev_t"].values
            pre = call[y & (t < 0)].mean() if (y & (t < 0)).any() else np.nan
            mid = call[y & (t >= 0) & (t <= 5)].mean() if (y & (t >= 0) & (t <= 5)).any() else np.nan
            post = call[y & (t > 5)].mean() if (y & (t > 5)).any() else np.nan
            timing = f"{pre:5.3f} /{mid:5.3f} /{post:5.3f}"
        print(f"  {name:24s} {int(y.sum()):7,d}  {a:6.3f} {ap:6.3f} | {timing} | {dl[y].mean():8.4f} {dl[~y].mean():8.4f} | {at:.3f}")

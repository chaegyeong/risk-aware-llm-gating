"""사건 한가운데 호출률이 낮은 청크 찾기: 사건창(notice) 또는 TTC<=3s 구간에서 호출이 적고 그 전후에는 있는 청크."""
import sys, numpy as np, pandas as pd
f = pd.read_parquet(sys.argv[1]); f["ttc"] = f[["ttc_walker","ttc_vehicle"]].min(axis=1)
f["risk"] = (f["ttc"] <= 3) | (f["ev_t"].notna() & (f["ev_t"] >= 0) & (f["ev_t"] <= 5))
f["pre"] = f["ev_t"].notna() & (f["ev_t"] < 0) & (f["ev_t"] >= -10)
rows = []
for n, d in f.groupby("chunk"):
    if len(d) < 200 or d.risk.sum() < 15 or d.call.sum() < 5: continue
    rows.append(dict(chunk=n, n=len(d), call=d.call.mean(), call_risk=d.call[d.risk].mean(), call_pre=d.call[d.pre].mean() if d.pre.any() else np.nan,
                     n_risk=int(d.risk.sum()), ped_ttc=int((d.ttc_walker <= 3).sum()), theta_risk=d.p_call[d.risk].mean(), theta_other=d.p_call[~d.risk].mean()))
r = pd.DataFrame(rows); r["gap"] = r.call - r.call_risk
print(r.sort_values("gap", ascending=False).head(8).round(3).to_string(index=False))

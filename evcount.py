import pandas as pd, numpy as np
f = pd.read_parquet("runs/G3_eval_offval_last_all.parquet").sort_values(["chunk","frame"]).reset_index(drop=True)
c = f["chunk"].values
def cnt(mask, ch):
    m = np.asarray(mask, bool); prev = np.r_[False, m[:-1] & (ch[1:] == ch[:-1])]
    return int(m.sum()), int((m & ~prev).sum())
ev = f["ev_t"].notna() & (f["ev_t"] >= -10) & (f["ev_t"] <= 15)
sp = f.groupby("chunk")["speed"].shift(-5) - f["speed"]
K = {"ped_approach": (f["ttc_walker"] <= 3).fillna(False),
     "ped_cutin": ev & (f["ev_id"] == "ped"),
     "bike": ev & (f["ev_id"] == "bike"),
     "veh_approach": (f["ttc_vehicle"] <= 3).fillna(False),
     "redveh": ev & f["ev_id"].isin(["redveh_left", "redveh_ahead"]),
     "decel": (sp <= -2.0).fillna(False),
     "junction": f["is_junction"] == 1}
print("total frames", len(f), "chunks", f["chunk"].nunique())
for k, m in K.items(): print(f"{k:14s} frames, events =", cnt(m.values, c))
for k in ["ped", "bike", "redveh_left", "redveh_ahead"]:
    print(f"notice ev_t==0 {k}:", int(((f['ev_t'] == 0) & (f['ev_id'] == k)).sum()))
L = pd.read_parquet("outputs/inpath_labels.parquet").sort_values(["chunk","frame"]).reset_index(drop=True)
print("inpath cols", L.columns.tolist())
for col in L.columns:
    if col in ("chunk", "frame"): continue
    v = L[col].dropna()
    if len(v) and v.isin([0, 1, True, False]).all():
        print(f"inpath {col:14s} frames, events =", cnt(L[col].fillna(0).astype(bool).values, L["chunk"].values))

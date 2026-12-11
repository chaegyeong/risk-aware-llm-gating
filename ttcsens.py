import pandas as pd
from sklearn.metrics import roc_auc_score
M = [("재현", "runs/D1_eval_offval_ep1_risk_all.parquet"), ("대조군", "runs/G0_eval_offval_last_all.parquet"), ("제안", "runs/G3_eval_offval_last_all.parquet")]
for name, p in M:
    f = pd.read_parquet(p, columns=["p_call","ttc_walker","ttc_vehicle"])
    row = []
    for col, lab in (("ttc_walker","보행자"),("ttc_vehicle","차량")):
        for t in (2, 2.5, 3, 4):
            y = (f[col] <= t).fillna(False)
            row.append(f"{lab}{t}s {roc_auc_score(y, f.p_call):.2f} (n={int(y.sum())})")
    print(name, " | ".join(row))

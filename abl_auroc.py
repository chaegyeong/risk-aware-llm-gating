import pandas as pd, numpy as np, glob, os
from sklearn.metrics import roc_auc_score
COLS=["p_call","ped_present","ttc_walker","is_junction","L_llm","delta"]
RUNS=[("G3 (γ1,B.25,w10)","G3"),("γ_r 0.5","G3g05"),("γ_r 2.0","G3g2"),("B 0.15","G3b15"),("B 0.35","G3b35"),("w_B 1","G3w1"),("w_B 3","G3w3")]
def load(r):
    p=f"runs/{r}_eval_offval_last_all.parquet"
    if os.path.exists(p): return pd.read_parquet(p, columns=COLS)
    fs=sorted(glob.glob(f"runs/{r}_eval_offval_last/*.parquet")); df=pd.concat(map(pd.read_parquet,fs)); df.to_parquet(p); return df
print(f"{'run':20s} {'call>0.5':>8} {'AUC_ped':>8} {'AUC_junc':>8} {'L_llm':>7} {'Δ':>7}")
for n,r in RUNS:
    d=load(r); s=d.p_call.values
    ped=((d.ped_present>0)&(d.ttc_walker<=3)).values.astype(int)
    jc=(d.is_junction>0).values.astype(int)
    a1=roc_auc_score(ped,s) if ped.sum()>0 else float('nan'); a2=roc_auc_score(jc,s)
    print(f"{n:20s} {100*(s>0.5).mean():7.1f}% {a1:8.3f} {a2:8.3f} {d.L_llm.mean():7.4f} {d.delta.mean():7.4f}")

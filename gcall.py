import pandas as pd, numpy as np, sys, glob
sys.path.insert(0, '.'); from vlmgate.instr import nav_class
def nav(df): return df['nav_id'].map(lambda n: n >= 0 and (nav_class(int(n)) in (1,2,4,5) or int(n) in (48,49))).values
def hz(df): return (df['ttc_walker'].fillna(99) <= 3).values
for f in ['runs/L2_eval_offval_ep1_all.parquet', 'runs/G3_eval_offval_last_all.parquet'] + sorted(glob.glob('runs/G3[gbw]*_eval_offval_last_all.parquet')):
    try: df = pd.read_parquet(f)
    except Exception: continue
    th = df['p_call'].values; n = nav(df); h = hz(df)
    tau = np.quantile(th, 1 - 0.167)
    q = np.quantile(th, [.5, .9, .99]).round(3)
    for name, c in [('τ=0.5', th > .5), (f'τ={tau:.3f}', th > tau)]:
        print(f"{f.split('/')[-1][:30]:30s} {name:9s} all {c.mean():.3f} nav {c[n].mean():.3f} other {c[~n].mean():.3f} ped-risk {c[h].mean():.3f}   θ q50/90/99 {q}")

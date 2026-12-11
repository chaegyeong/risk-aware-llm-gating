import sys, glob, re, numpy as np, pandas as pd
SEEN = {3, 5}
def load(d):
    f = pd.concat([pd.read_parquet(p) for p in glob.glob(d.rstrip("/") + "/*.parquet")], ignore_index=True)
    f["town"] = f["chunk"].str.extract(r"town(\d+)")[0].astype(int)
    return f
def table(f, tag):
    th, fa, ll, dl = f.p_call.values, f.L_out_fast.values, f.L_out_llm.values, f.delta_marginal.values
    n = len(f); rng = np.random.default_rng(0)
    L = lambda m: np.where(m, ll, fa).mean()
    fx = {c[11:]: f[c].mean() for c in f.columns if c.startswith("L_out_fixed")}
    print(f"  [{tag}] {n:,} 프레임 | fast {fa.mean():.4f} llm {ll.mean():.4f} 이득 {fa.mean()-ll.mean():+.4f} | 원래 call {f.call.mean():.3f}")
    for r in [0.05, 0.1, 0.25, 0.28, 0.5]:
        k = int(r * n); m = np.zeros((3, n), bool)
        m[0, np.argsort(-(th + 1e-9 * rng.random(n)))[:k]] = True
        m[1, rng.choice(n, k, replace=False)] = True
        m[2, np.argsort(-dl)[:k]] = True
        fs = fx.get(str(r), np.nan)
        print(f"    {r:4.2f}: learned {L(m[0]):.4f}  random {L(m[1]):.4f}  fixed {fs:.4f}  oracle {L(m[2]):.4f}")
for d in sys.argv[1:]:
    f = load(d); print(f"== {d}")
    table(f[f.town.isin(SEEN)], "학습 타운 03·05")
    table(f[~f.town.isin(SEEN)], "처음 보는 타운")

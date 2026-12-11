import pandas as pd, numpy as np
L = pd.read_parquet("outputs/inpath_labels.parquet").sort_values(["kind","chunk","frame"]).reset_index(drop=True)
print("rows", len(L))
print(L.groupby("kind")["inpath"].agg(["sum","count"]))
for k, g in L.groupby("kind"):
    m = g["inpath"].fillna(0).astype(bool).values
    ch = g["chunk"].values; fr = g["frame"].values
    prev = np.r_[False, m[:-1] & (ch[1:] == ch[:-1]) & (np.diff(fr) <= 2)]
    print(k, "frames", int(m.sum()), "events", int((m & ~prev).sum()))

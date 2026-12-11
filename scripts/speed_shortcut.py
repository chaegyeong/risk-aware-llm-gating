import pandas as pd, numpy as np
for run in ["G_oracle_ext", "G_llm_ext"]:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet")
    ev = np.zeros(len(df), bool)
    for c, g in df.groupby("chunk"):
        idx, fr = g.index.values, g["frame"].values
        for t in fr[g["new_actor_d"].fillna(99).values <= 15]:
            ev[idx[(fr >= t - 20) & (fr <= t + 30)]] = True
    df["ev"] = ev
    df["sbin"] = pd.cut(df.speed, [-1, 1, 3, 5, 7, 99], labels=["0-1", "1-3", "3-5", "5-7", "7+"])
    t = df.groupby(["sbin", "ev"], observed=True).call.mean().unstack()
    n = df.groupby(["sbin", "ev"], observed=True).size().unstack()
    print(f"\n{run}  호출률 (열: 대조/사건), n")
    print(pd.concat([t.round(3), n], axis=1, keys=["call", "n"]))
    # 속도 층화 후 사건 창 과호출 (대조군 속도 분포로 재가중)
    w = n[True] / n[True].sum()
    print(f"  원래 사건/대조 = {df[df.ev].call.mean():.3f}/{df[~df.ev].call.mean():.3f}   "
          f"속도 층화 후 대조군(사건 속도분포 가중) = {(t[False]*w).sum():.3f}")

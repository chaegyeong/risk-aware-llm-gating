import pandas as pd, numpy as np
for run in ["G_oracle_ext", "G_llm_ext", "G_oracle_s1_ext", "G_llm_s1_ext"]:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet")
    ev = np.zeros(len(df), bool)
    for c, g in df.groupby("chunk"):
        idx, fr = g.index.values, g["frame"].values
        for t in fr[g["new_actor_d"].fillna(99).values <= 15]:
            ev[idx[(fr >= t - 20) & (fr <= t + 30)]] = True
    ctrl = ~ev
    print(run, f"n_ev={ev.sum()}",
          f"L_fast ev/ctrl={df.L_out_fast[ev].mean():.4f}/{df.L_out_fast[ctrl].mean():.4f}",
          f"L_llm ev/ctrl={df.L_out_llm[ev].mean():.4f}/{df.L_out_llm[ctrl].mean():.4f}",
          f"call ev/ctrl={df.call[ev].mean():.3f}/{df.call[ctrl].mean():.3f}")

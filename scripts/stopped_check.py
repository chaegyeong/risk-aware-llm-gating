import pandas as pd, numpy as np
df = pd.read_parquet("runs/G_llm_ext/frames_val.parquet")
ev = np.zeros(len(df), bool)
for c, g in df.groupby("chunk"):
    idx, fr = g.index.values, g["frame"].values
    for t in fr[g["new_actor_d"].fillna(99).values <= 15]:
        ev[idx[(fr >= t - 20) & (fr <= t + 30)]] = True
df["ev"] = ev; s = df[df.speed < 1].copy()
s["kind"] = np.where(s.should_brake.fillna(0) > 0, "brake", np.where(s.red_present.fillna(0) > 0, "red", "other"))
g = s.groupby(["kind", "ev"]).agg(n=("call", "size"), call=("call", "mean"), dv=("delta_value", "mean"),
                                   L_fast=("L_out_fast", "mean"), L_llm=("L_out_llm", "mean")).round(4)
print(g)

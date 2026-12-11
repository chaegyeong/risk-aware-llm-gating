import pandas as pd, numpy as np
from vlmgate.instr import TURN_IDS
for run in ["G_llm_ext", "G_llm_h5_ext", "G_llm_h20_ext"]:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet")
    ev = np.zeros(len(df), bool)
    for c, g in df.groupby("chunk"):
        idx, fr = g.index.values, g["frame"].values
        for t in fr[g["new_actor_d"].fillna(99).values <= 15]:
            ev[idx[(fr >= t - 20) & (fr <= t + 30)]] = True
    e = df[ev].copy()
    e["moving"] = np.where(e.speed >= 1, "moving", np.where(e.should_brake.fillna(0) > 0, "stop_brake", "stop_other"))
    g = e.groupby("moving").agg(n=("call", "size"), call=("call", "mean"), dv=("delta_value", "mean"),
                                 dv_neg=("delta_value", lambda x: (x < 0).mean()),
                                 turn=("nav_id", lambda x: x.isin(TURN_IDS).mean())).round(3)
    print(f"\n{run}\n{g}")
    m = e[e.moving == "moving"]
    print(f"  moving: 호출된 프레임 Δ={m[m.call > 0].delta_value.mean():+.4f}  안 부른 프레임 Δ={m[m.call == 0].delta_value.mean():+.4f}")

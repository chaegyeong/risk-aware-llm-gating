import pandas as pd, numpy as np
from vlmgate.instr import TURN_IDS
df = pd.read_parquet("runs/G_llm_ext/frames_val.parquet").sort_values(["chunk", "frame"]).reset_index(drop=True)
seg = (df.nav_id != df.groupby("chunk").nav_id.shift()).cumsum()
df["t_start"] = df.groupby(seg).cumcount() * 0.2
df["t_end"] = (df.groupby(seg).nav_id.transform("size") - 1 - df.groupby(seg).cumcount()) * 0.2
df["turn"] = df.nav_id.isin(TURN_IDS)
for name, key in [("구간 시작 후 (s)", "t_start"), ("구간 끝까지 (s)", "t_end")]:
    df["bin"] = pd.cut(df[key], [-0.1, 1, 2, 4, 6, 10, 999], labels=["0-1", "1-2", "2-4", "4-6", "6-10", "10+"])
    for turn in (True, False):
        g = df[df.turn == turn].groupby("bin", observed=True).agg(n=("call", "size"), call=("call", "mean"),
              dv=("delta_value", "mean"), harm=("delta_value", lambda x: (x < 0).mean()),
              harm_sum=("delta_value", lambda x: x.clip(upper=0).sum())).round(3)
        g["harm_sum"] = (g.harm_sum / len(df) * 1000).round(2)
        print(f"\n[{name}] {'회전' if turn else '비회전'} 지시 구간\n{g}")

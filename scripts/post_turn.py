import numpy as np, pandas as pd
from vlmgate.instr import TURN_IDS
df = pd.read_parquet("runs/G_llm_veto/frames_val.parquet").sort_values(["chunk", "frame"]).reset_index(drop=True)
rows = []
for c, g in df.groupby("chunk"):
    t = g.nav_id.isin(TURN_IDS).values; idx = g.index.values
    for e in np.where(t[:-1] & ~t[1:])[0]:                     # 회전 → 비회전 전환
        for k in range(1, 26):
            if e + k < len(g): rows.append((k * 0.2, g.call.values[e + k], g.delta_value.values[e + k]))
p = pd.DataFrame(rows, columns=["t", "call", "dv"]); p["bin"] = pd.cut(p.t, [0, 1, 2, 3, 4, 5.1])
print("회전 지시 종료 후 (전체 전환 %d건):" % (len(p) // 25))
print(p.groupby("bin", observed=True).agg(n=("dv", "size"), call=("call", "mean"), dv=("dv", "mean"), harm=("dv", lambda x: (x < 0).mean())).round(3))

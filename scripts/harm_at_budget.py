import pandas as pd, numpy as np
runs = ["G_llm_ext", "G_llm_h5_ext", "G_llm_h20_ext"]
print(f"{'run':16s}" + "".join(f"  | @{b:>2d}%: harm_call  net " for b in (10, 15, 30)))
for run in runs:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet"); s = run.ljust(16)
    for b in (10, 15, 30):
        thr = np.quantile(df.theta_logit, 1 - b / 100); c = df[df.theta_logit >= thr]; d = c.delta_value
        s += f"  |        {(d < 0).mean():6.3f}  {d.sum()/len(df)*1000:5.2f}"
    print(s)

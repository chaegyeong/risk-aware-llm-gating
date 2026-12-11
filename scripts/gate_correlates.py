import pandas as pd
from scipy.stats import spearmanr
for run in ["G_oracle_ext", "G_llm_ext", "G_llm_s1_ext"]:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet")
    r_d = spearmanr(df.theta_logit, df.delta_value).correlation
    r_f = spearmanr(df.theta_logit, df.L_out_fast).correlation
    r_n = spearmanr(df.theta_logit, -df.new_actor_d.fillna(99)).correlation
    print(f"{run}: rho(θ,Δ_v)={r_d:.3f}  rho(θ,L_fast)={r_f:.3f}  rho(θ,-new_actor_d)={r_n:.3f}")

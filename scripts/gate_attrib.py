import pandas as pd, numpy as np
from vlmgate.instr import TURN_IDS
for run in ["G_oracle_ext", "G_llm_ext"]:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet")
    ev = np.zeros(len(df), bool)
    for c, g in df.groupby("chunk"):
        idx, fr = g.index.values, g["frame"].values
        for t in fr[g["new_actor_d"].fillna(99).values <= 15]:
            ev[idx[(fr >= t - 20) & (fr <= t + 30)]] = True
    X = pd.DataFrame(dict(
        L_fast=df.L_out_fast, delta_v=df.delta_value, turn=df.nav_id.isin(TURN_IDS).astype(float),
        speed=df.speed, junction=df.is_junction.fillna(0).astype(float), ev=ev.astype(float),
        ped=df.ped_present.fillna(0).astype(float), veh=df.veh_present.fillna(0).astype(float),
        d_walker=-df.d_walker.fillna(60).clip(upper=60), d_vehicle=-df.d_vehicle.fillna(60).clip(upper=60)))
    Xs = (X - X.mean()) / X.std()
    A = np.c_[np.ones(len(Xs)), Xs.values]
    y = (df.theta_logit - df.theta_logit.mean()) / df.theta_logit.std()
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - ((y - A @ beta) ** 2).sum() / (y ** 2).sum()
    print(f"\n{run}  R2={r2:.3f}  (표준화 계수, 절댓값 클수록 θ 를 설명)")
    for k, b in sorted(zip(X.columns, beta[1:]), key=lambda t: -abs(t[1])): print(f"  {k:10s} {b:+.3f}")
    # 사건 창 안에서만 다시
    m = ev
    beta_e = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
    print("  [사건 창 내부] " + "  ".join(f"{k}={b:+.2f}" for k, b in sorted(zip(X.columns, beta_e[1:]), key=lambda t: -abs(t[1]))[:4]))

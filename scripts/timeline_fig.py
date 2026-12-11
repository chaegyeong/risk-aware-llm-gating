"""논문 Fig.7 스타일: 청크 하나의 시간축에 게이트 호출·사건창·TTC 를 겹쳐 그린다.
python scripts/timeline_fig.py runs/B0_allt_eval_offval_last_all.parquet [--chunk NAME] [--top 4] [--out figs/]"""
import argparse, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("--chunk", default=None)
ap.add_argument("--top", type=int, default=4); ap.add_argument("--out", default="figs"); a = ap.parse_args()
f = pd.read_parquet(a.parquet); os.makedirs(a.out, exist_ok=True)
f["ev"] = f["ev_t"].notna() & (f["ev_t"] >= -10) & (f["ev_t"] <= 15)
f["ttc"] = f[["ttc_walker", "ttc_vehicle"]].min(axis=1)
if a.chunk: chunks = [a.chunk]
else:   # 사건 종류가 많고 호출도 있는 청크 우선
    g = f.groupby("chunk").agg(n=("frame", "size"), ev=("ev", "sum"), kinds=("ev_id", lambda s: s.dropna().nunique()), call=("call", "sum"))
    chunks = g[(g.n > 300) & (g.ev > 20) & (g.call > 3)].sort_values(["kinds", "ev"], ascending=False).head(a.top).index.tolist()
for name in chunks:
    d = f[f.chunk == name].sort_values("frame"); t = (d["frame"].values - d["frame"].values[0]) / 10.0
    fig, ax = plt.subplots(3, 1, figsize=(14, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1, 1]})
    # 1) 사건창 + 호출
    for kind, col in [("ped", "#E4572E"), ("bike", "#F2A541"), ("redveh_left", "#9C27B0"), ("redveh_ahead", "#9C27B0")]:
        m = d["ev"].values & (d["ev_id"].values == kind)
        if m.any(): ax[0].fill_between(t, 0, 1, where=m, color=col, alpha=0.25, label={"ped": "보행자", "bike": "자전거"}.get(kind, "신호위반 차량"), step="mid")
    jm = (d["is_junction"].values == 1) if "is_junction" in d else np.zeros(len(d), bool)
    if jm.any(): ax[0].fill_between(t, 0, 1, where=jm, color="#065A82", alpha=0.12, label="교차로", step="mid")
    c = d["call"].values > 0
    ax[0].vlines(t[c], 0.1, 0.9, color="#1A1D23", lw=1.2, label=f"LLM 호출 ({c.mean():.0%})")
    ax[0].set_ylim(0, 1); ax[0].set_yticks([]); ax[0].set_ylabel("호출 · 사건")
    h, l = ax[0].get_legend_handles_labels(); ax[0].legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="upper right", ncol=5, fontsize=8, frameon=False)
    # 2) θ
    ax[1].plot(t, d["p_call"].values, color="#065A82", lw=1); ax[1].axhline(0.5, color="#9AA5B1", ls="--", lw=0.8); ax[1].set_ylabel("θ (게이트)"); ax[1].set_ylim(0, 1)
    # 3) TTC
    ttc = d["ttc"].clip(upper=10).values; ax[2].plot(t, ttc, color="#E4572E", lw=1); ax[2].axhline(3, color="#9AA5B1", ls="--", lw=0.8)
    ax[2].set_ylabel("TTC (s)"); ax[2].set_ylim(0, 10); ax[2].set_xlabel("시간 (s)")
    fig.suptitle(f"{name}  — 호출 {c.sum()}/{len(d)} 프레임", fontsize=10); fig.tight_layout()
    p = os.path.join(a.out, f"timeline_{name}.png"); fig.savefig(p, dpi=130); plt.close(fig); print(p)

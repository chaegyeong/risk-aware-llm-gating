"""AdaDrive Fig.7 style: one timeline with LLM-call segments + event band + camera thumbnails.
python scripts/fig7_style.py runs/B0_allt_eval_offval_last_all.parquet [--chunk NAME] [--top 3] [--n-thumb 7]"""
import argparse, os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
import sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config, raw_dir, load_chunks
ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("--chunk", default=None)
ap.add_argument("--top", type=int, default=3); ap.add_argument("--n-thumb", type=int, default=7); ap.add_argument("--out", default="figs"); a = ap.parse_args()
cfg = load_config(); os.makedirs(a.out, exist_ok=True)
route_of = {os.path.basename(c["route"].rstrip("/")): c["route"] for c in load_chunks(cfg)}
for b in glob.glob(os.path.join(cfg["paths"]["data_root"], "batches", "*.json")) + [os.path.join(cfg["paths"]["data_root"], "chunks_full.json")]:
    if os.path.exists(b):
        import json
        for c in json.load(open(b)): route_of.setdefault(os.path.basename(c["route"].rstrip("/")), c["route"])
f = pd.read_parquet(a.parquet)
f["ev"] = f["ev_t"].notna() & (f["ev_t"] >= -10) & (f["ev_t"] <= 15)
def img_dir(name):
    r = route_of.get(name); d = raw_dir(cfg, r) if r else None
    for sub in ("rgb_full", "rgb_front", "rgb"):
        if d and os.path.isdir(os.path.join(d, sub)): return os.path.join(d, sub)
    return None
if a.chunk: chunks = [a.chunk]
else:
    g = f.groupby("chunk").agg(n=("frame", "size"), ev=("ev", "sum"), kinds=("ev_id", lambda s: s.dropna().nunique()), call=("call", "sum"))
    cand = g[(g.n > 300) & (g.ev > 20) & (g.call > 3)].sort_values(["kinds", "ev"], ascending=False).index.tolist()
    chunks = [c for c in cand if img_dir(c)][:a.top]
    print("with images:", len(chunks), "of", len(cand))
EV_COL = {"ped": "#E4572E", "bike": "#F2A541", "redveh_left": "#8E44AD", "redveh_ahead": "#8E44AD"}
EV_LBL = {"ped": "Pedestrian", "bike": "Cyclist", "redveh_left": "Red-light vehicle", "redveh_ahead": "Red-light vehicle"}
for name in chunks:
    d = f[f.chunk == name].sort_values("frame").reset_index(drop=True); fr = d["frame"].values; t = (fr - fr[0]) / 10.0
    call = d["call"].values > 0; idir = img_dir(name)
    # thumbnails: split between called frames (top row) and event frames not called (bottom row)
    def pick(mask, k):
        idx = np.where(mask)[0]
        if len(idx) == 0: return []
        return list(np.unique(np.linspace(0, len(idx) - 1, min(k, len(idx))).astype(int).tolist() and idx[np.linspace(0, len(idx) - 1, min(k, len(idx))).astype(int)]))
    ttcw = d["ttc_walker"].fillna(1e9).values; ttcv = d["ttc_vehicle"].fillna(1e9).values
    risk = (np.minimum(ttcw, ttcv) <= 3) | (d["ev"].values & (d["ev_t"].values >= 0) & (d["ev_t"].values <= 5))
    top_i = pick(call, a.n_thumb); bot_i = pick(risk & ~call & (ttcw <= 3), a.n_thumb) or pick(risk & ~call, a.n_thumb)
    fig = plt.figure(figsize=(16, 6.4)); gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.0, 2.2], hspace=0.08)
    ax_t = fig.add_subplot(gs[1]); ax_t.set_xlim(t[0], t[-1]); ax_t.set_ylim(0, 1); ax_t.axis("off")
    ax_t.hlines(0.62, t[0], t[-1], color="#2B2B2B", lw=2); ax_t.annotate("", xy=(t[-1], 0.62), xytext=(t[-1] - 1, 0.62), arrowprops=dict(arrowstyle="-|>", color="#2B2B2B", lw=2))
    for i in np.where(call)[0]: ax_t.add_patch(plt.Rectangle((t[i] - 0.1, 0.5), 0.2, 0.24, color="#21295C", lw=0))
    for kind, col in EV_COL.items():
        m = d["ev"].values & (d["ev_id"].values == kind)
        for i in np.where(m)[0]: ax_t.add_patch(plt.Rectangle((t[i] - 0.1, 0.2), 0.2, 0.18, color=col, lw=0, alpha=0.9))
    ax2 = ax_t.twinx(); ax2.set_ylim(0, 1); ax2.plot(t, d["p_call"].values, color="#065A82", lw=0.9, alpha=0.8); ax2.axis("off")
    for i in np.where(risk)[0]: ax_t.add_patch(plt.Rectangle((t[i] - 0.1, 0.0), 0.2, 0.18, color="#E4572E", lw=0, alpha=0.9))
    ax_t.text(t[0], 0.86, f"LLM calls  ({call.mean():.0%} of frames; in risk windows {call[risk].mean():.0%})   —  thin line: gate score \u03b8", fontsize=10, color="#21295C", va="bottom")
    ax_t.text(t[-1], 0.02, "\u25A0 risk window (TTC \u2264 3 s or event onset)", fontsize=9, color="#E4572E", va="bottom", ha="right")
    def row(ax_gs, idxs, label, col):
        n = max(len(idxs), 1); axs = ax_gs.subgridspec(1, n, wspace=0.05)
        for j, i in enumerate(idxs):
            ax = fig.add_subplot(axs[0, j]); ax.axis("off")
            p = os.path.join(idir, f"{int(fr[i]):04d}.jpg")
            if os.path.exists(p):
                im = Image.open(p); w, h = im.size; im = im.crop((0, 0, w, h // 4)) if h > w else im   # rgb_full: 4 views stacked -> front
                ax.imshow(im)
            ev = d["ev_id"].values[i]; ttc = d[["ttc_walker", "ttc_vehicle"]].min(axis=1).values[i]
            cap = f"t={t[i]:.1f}s"
            if isinstance(ev, str) and d["ev"].values[i]: cap += f"\n{EV_LBL.get(ev, ev)}"
            if ttc == ttc and ttc < 5: cap += f"  TTC {ttc:.1f}s"
            ax.set_title(cap, fontsize=8, color=col, pad=2)
            ax_t.plot([t[i], t[i]], [0.74, 1.0] if col == "#21295C" else [0.0, 0.2], color=col, lw=0.7, alpha=0.6)
        fig.text(0.01, 0.84 if col == "#21295C" else 0.1, label, fontsize=11, color=col, fontweight="bold", rotation=90, va="center")
    row(gs[0], top_i, "Called", "#21295C"); row(gs[2], bot_i, "Risk, not called", "#E4572E")
    fig.suptitle(f"{name}   (official val, all-town model)", fontsize=11, y=0.995)
    p = os.path.join(a.out, f"fig7_{name}.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); print(p)

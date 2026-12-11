"""Fig.7 style, single color. python scripts/fig7_clean.py <parquet> --chunk NAME [--n-thumb 6]"""
import argparse, os, glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
import sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config, raw_dir
ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("--chunk", required=True)
ap.add_argument("--n-thumb", type=int, default=6); ap.add_argument("--out", default="figs"); a = ap.parse_args()
cfg = load_config(); root = cfg["paths"]["data_root"]; os.makedirs(a.out, exist_ok=True)
route = None
for b in glob.glob(f"{root}/batches/*.json") + [f"{root}/chunks_full.json"]:
    for c in json.load(open(b)):
        if os.path.basename(c["route"].rstrip("/")) == a.chunk: route = c["route"]
idir = os.path.join(raw_dir(cfg, route), "rgb_full")
f = pd.read_parquet(a.parquet); d = f[f.chunk == a.chunk].sort_values("frame").reset_index(drop=True)
fr = d["frame"].values; t = (fr - fr[0]) / 10.0; call = d["call"].values > 0
ttcw = d["ttc_walker"].fillna(1e9).values; risk = ttcw <= 3
junc = (d["is_junction"].values == 1) if "is_junction" in d else np.zeros(len(d), bool)
NAVY, GREY, LGREY = "#2B3A67", "#8A8F98", "#E6E8EC"
def pick(mask, k):
    idx = np.where(mask)[0]
    return [] if len(idx) == 0 else list(idx[np.linspace(0, len(idx) - 1, min(k, len(idx))).astype(int)])
# top: called frames (spread), bottom: risk & not called
top_i = pick(call, a.n_thumb); bot_i = pick(risk & ~call, a.n_thumb)
fig = plt.figure(figsize=(16, 6.0)); gs = fig.add_gridspec(3, 1, height_ratios=[2.3, 0.9, 2.3], hspace=0.05)
ax = fig.add_subplot(gs[1]); ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 1); ax.axis("off")
for i in np.where(risk)[0]: ax.add_patch(plt.Rectangle((t[i] - 0.1, 0.33), 0.2, 0.34, color=LGREY, lw=0))
ax.hlines(0.5, t[0], t[-1], color="#222", lw=1.8); ax.annotate("", xy=(t[-1] + 0.5, 0.5), xytext=(t[-1] - 0.5, 0.5), arrowprops=dict(arrowstyle="-|>", color="#222", lw=1.8))
for i in np.where(call)[0]: ax.add_patch(plt.Rectangle((t[i] - 0.1, 0.36), 0.2, 0.28, color=NAVY, lw=0))
ax.text(t[0], 0.92, f"LLM activation  ({call.mean():.0%} of frames)", fontsize=10.5, color=NAVY, va="top")
ax.text(t[-1], 0.08, "shaded: pedestrian within 3 s (TTC)  ·  bottom row: pedestrian ahead, gate off", fontsize=9.5, color=GREY, va="bottom", ha="right")
def load(i):
    p = os.path.join(idir, f"{int(fr[i]):04d}.jpg"); im = Image.open(p); w, h = im.size
    return im.crop((0, 0, w, h // 4)) if h > w else im
def row(g, idxs, col, where, label):
    n = max(len(idxs), 1); sub = g.subgridspec(1, n, wspace=0.06)
    for j, i in enumerate(idxs):
        a_ = fig.add_subplot(sub[0, j]); a_.imshow(load(i)); a_.set_xticks([]); a_.set_yticks([])
        for sp in a_.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(1.5)
        cap = f"{t[i]:.0f} s" + ("  ·  junction" if junc[i] else "") + (f"  ·  TTC {ttcw[i]:.1f} s" if ttcw[i] < 5 else "")
        a_.set_title(cap, fontsize=9, color=col, pad=3)
        ax.plot([t[i], t[i]], [0.64, 1.0] if where == "top" else [0.0, 0.36], color=col, lw=0.8, alpha=0.7)
    fig.text(0.005, 0.80 if where == "top" else 0.19, label, fontsize=10.5, color=col, fontweight="bold", rotation=90, va="center")
row(gs[0], top_i, NAVY, "top", "Activated")
row(gs[2], bot_i, GREY, "bot", "Not activated")
fig.suptitle(f"{a.chunk.split('_')[1].capitalize()} route, official val, all-town model", fontsize=11, y=1.0)
p = os.path.join(a.out, f"fig7c_{a.chunk}.png"); fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); print(p)

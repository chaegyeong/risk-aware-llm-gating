import pandas as pd, numpy as np, os, glob, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

MODE = sys.argv[2] if len(sys.argv) > 2 else "c1"
ALL = {"base": ("Baseline gate (AdaDrive)", "runs/C0d_eval_offval_last_all.parquet"),
       "c1": ("Risk-penalty gate", "runs/C1_risk_eval_offval_last_all.parquet"),
       "c5": ("Risk-weighted LoRA (C5)", "runs/C5_brake_eval_offval_last_all.parquet")}
RUNS = [ALL[m] for m in MODE.split("+")]
data = {n: pd.read_parquet(p) for n, p in RUNS}
base = data[RUNS[0][0]]
LAB = pd.read_parquet("outputs/inpath_labels.parquet")
def add_inpath(d):
    d = d.copy(); d["frame"] = d.frame.astype(int)
    for k in ("w", "v"):
        lk = LAB[LAB.kind == k][["chunk", "frame", "inpath"]].rename(columns={"inpath": "in_" + k})
        d = d.merge(lk, on=["chunk", "frame"], how="left")
    d["in_w"] = d.in_w.fillna(0).astype(int); d["in_v"] = d.in_v.fillna(0).astype(int)
    d["in_risk"] = ((d.in_w + d.in_v) > 0).astype(int)
    d["old_risk"] = ((d.ttc_walker <= 3) | (d.ttc_vehicle <= 3)).astype(int)
    return d
data = {n: add_inpath(v) for n, v in data.items()}; base = data[RUNS[0][0]]

def img_ok(c, f): return os.path.exists(f"data/raw/{c}/rgb_full/{int(f):04d}.jpg")
def segs(mask, fr):
    out, s = [], None
    for m, f in zip(mask, fr):
        if m and s is None: s = f
        if not m and s is not None: out.append((s, prev)); s = None
        prev = f
    if s is not None: out.append((s, prev))
    return out

# pick chunk
cands = []
for c in base.chunk.unique():
    if not os.path.isdir(f"data/raw/{c}/rgb_full"): continue
    t = base[base.chunk == c]
    nj = int((t.is_junction == 1).sum()); nw = int((t.ttc_walker <= 3).sum()); nv = int((t.ttc_vehicle <= 3).sum())
    ni = sum(img_ok(c, f) for f in t.frame)
    cands.append((c, len(t), nj, nw, nv, ni))
    print(f"{c}: frames {len(t)} junction {nj} walkerTTC {nw} vehicleTTC {nv} images {ni}")
pick = sys.argv[1] if len(sys.argv) > 1 else max(cands, key=lambda z: (z[3] > 0) * 2 + (z[2] > 0) + (z[4] > 0) * 0.5 + z[5] / 1e4)[0]
print("\n== chunk:", pick)

t = base[base.chunk == pick].sort_values("frame")
fr = t.frame.values; img_fr = [f for f in fr if img_ok(pick, f)]
def nearest_img(f): return min(img_fr, key=lambda g: abs(g - f)) if img_fr else None

# key frames
keys = [("Start", fr[0])]
js = sorted(segs((t.is_junction == 1).values, fr), key=lambda s: -(s[1] - s[0]))
for i, (a, b) in enumerate(sorted(js[:2])): keys.append(("Junction", (a + b) // 2))
w = t[t.in_w == 1]
if len(w): r = w.loc[w.d_walker.idxmin()]; keys.append((f"Pedestrian in path\nTTC {r.ttc_walker:.1f}s, {r.d_walker:.0f} m", r.frame))
v = t[t.in_v == 1]
if len(v): r = v.loc[v.d_vehicle.idxmin()]; keys.append((f"Vehicle/bike in path\nTTC {r.ttc_vehicle:.1f}s, {r.d_vehicle:.0f} m", r.frame))
calm = t[(t.is_junction == 0) & ~(t.ttc_walker <= 3) & ~(t.ttc_vehicle <= 3)]
if len(calm): keys.append(("Cruising", calm.frame.values[len(calm) // 2]))
keys = sorted([(n, nearest_img(f)) for n, f in keys if nearest_img(f) is not None], key=lambda z: z[1])

nr = len(RUNS); W = 16
fig = plt.figure(figsize=(W, 3.6 + 1.5 * nr), dpi=150)
x0, x1 = fr[0], fr[-1]
# thumbnails
tw = 0.92 / max(len(keys), 1)
for i, (n, f) in enumerate(keys):
    im = Image.open(f"data/raw/{pick}/rgb_full/{int(f):04d}.jpg"); w, h = im.size; im = im.crop((0, 0, w, h // 4))
    ax = fig.add_axes([0.04 + i * tw, 0.52, tw - 0.01, 0.42]); ax.imshow(im); ax.axis("off")
    red = "TTC" in n
    ax.set_title(n, fontsize=10, color="#B33A0B" if red else "#1A1D23", fontweight="bold" if red else "normal")
    for s in ax.spines.values(): s.set_visible(False)
    fig.add_artist(plt.Line2D([0.04 + i * tw + (tw - 0.01) / 2, 0.04 + 0.92 * (f - x0) / (x1 - x0)], [0.52, 0.45], color="#8A94A6", lw=0.8))
# timelines
hgt = 0.36 / nr
for k, (name, _) in enumerate(RUNS):
    d = data[name]; d = d[d.chunk == pick].sort_values("frame")
    ax = fig.add_axes([0.04, 0.45 - (k + 1) * hgt + 0.03, 0.92, hgt * 0.55])
    for a, b in segs((d.is_junction == 1).values, d.frame.values): ax.axvspan(a, b + 1, ymin=0, ymax=1, color="#CFE3F2", lw=0)
    for a, b in segs((d.old_risk == 1).values, d.frame.values): ax.axvspan(a, b + 1, ymin=0, ymax=0.15, color="#B8BEC8", lw=0)
    for a, b in segs((d.in_risk == 1).values, d.frame.values): ax.axvspan(a, b + 1, color="#E8743B", alpha=0.85, lw=0)
    for a, b in segs((d.call == 1).values, d.frame.values): ax.add_patch(plt.Rectangle((a, 0.3), b - a + 1, 0.4, color="#2F3B52", lw=0))
    ax.axhline(0.5, color="#8A94A6", lw=0.8, zorder=0)
    ax.set_xlim(x0, x1); ax.set_ylim(0, 1); ax.set_yticks([])
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    jr = d[d.is_junction == 1].call.mean() if (d.is_junction == 1).any() else float("nan")
    rk = d.in_risk == 1; rr = d[rk].call.mean() if rk.any() else float("nan")
    ax.set_title(f"{name}:  call rate overall {d.call.mean()*100:.0f}% | junction {jr*100:.0f}% | in-path risk {rr*100:.0f}%", fontsize=10, loc="left")
    if k < nr - 1: ax.set_xticklabels([])
    else: ax.set_xlabel("frame (10 Hz)")
    print(f"{name}: overall {d.call.mean():.3f} junction {jr:.3f} risk {rr:.3f}")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#2F3B52", label="LLM called"), Patch(color="#CFE3F2", label="Junction"), Patch(color="#E8743B", label="In-path risk (TTC<=3 s, ahead 0-20 m, |lat|<2 m)"), Patch(color="#B8BEC8", label="TTC<=3 s, any direction")],
           loc="lower right", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.96, 0.0))
out = f"outputs/fig7/fig7_inpath_{MODE.replace('+','_')}_{pick}.png"; fig.savefig(out, facecolor="white"); print("saved", out)

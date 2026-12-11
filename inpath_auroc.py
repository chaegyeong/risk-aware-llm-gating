import pandas as pd, numpy as np, json, os, glob, sys
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def find(p):
    g = sorted(glob.glob(p)); return g[0] if g else None
MODELS = [("C0 (no risk term)", find("runs/C0_full*eval*offval*last*_all.parquet") or find("runs/C0_full*eval*_all.parquet")),
          ("C1 risk-penalty gate", "runs/C1_risk_eval_offval_last_all.parquet"),
          ("C0d baseline", "runs/C0d_eval_offval_last_all.parquet"),
          ("C2 risk-weighted LoRA", find("runs/C2*eval_offval*_all.parquet")),
          ("C5 brake head", "runs/C5_brake_eval_offval_last_all.parquet")]
MODELS = [(n, p) for n, p in MODELS if p and os.path.exists(p)]
print("models:", MODELS, flush=True)
ref = pd.read_parquet(MODELS[0][1], columns=["chunk","frame","command","ttc_walker","ttc_vehicle"])

def load_meas(raw):
    try:
        m = json.load(open(f"{raw}/measurements_all.json"))
        if isinstance(m, list): return {i: d for i, d in enumerate(m)}
        if isinstance(m, dict) and "x" in m: return {i: {"x": m["x"][i], "y": m["y"][i]} for i in range(len(m["x"]))}
    except Exception: pass
    return None

def one(args):
    c, frames_w, frames_v = args
    raw = f"data/raw/{c}"
    if not os.path.isdir(f"{raw}/actors_data"): return []
    M = load_meas(raw)
    def meas(f):
        if M is not None and f in M: return M[f]
        return json.load(open(f"{raw}/measurements/{f:04d}.json"))
    out = []
    for kind, tp, frames in (("w", 1, frames_w), ("v", 0, frames_v)):
        for f in frames:
            try:
                a = json.load(open(f"{raw}/actors_data/{f:04d}.json")); m, m0, m1 = meas(f), meas(f-1), meas(f+1)
            except Exception: continue
            fwd = np.array([m1["x"]-m0["x"], m1["y"]-m0["y"]]); n = np.linalg.norm(fwd)
            if n < 0.05: continue
            fwd /= n; left = np.array([-fwd[1], fwd[0]]); best = None
            for x in a.values():
                if x.get("tpe") != tp: continue
                p = np.array(x["loc"][:2]) - np.array([m["x"], m["y"]]); d = np.linalg.norm(p)
                if d < 1.0: continue
                if best is None or d < best[0]: best = (d, p @ fwd, p @ left)
            if best: out.append((c, f, kind, int(0 < best[1] < 20 and abs(best[2]) < 2.0)))
    return out

jobs = []
for c, g in ref.groupby("chunk"):
    jobs.append((c, g[g.ttc_walker <= 3].frame.astype(int).tolist(), g[g.ttc_vehicle <= 3].frame.astype(int).tolist()))
if os.path.exists("outputs/inpath_labels.parquet"):
    L = pd.read_parquet("outputs/inpath_labels.parquet"); print("reuse saved labels")
else:
    with Pool(4) as pool:
        rows = [r for res in pool.imap_unordered(one, jobs, chunksize=2) for r in res]
    L = pd.DataFrame(rows, columns=["chunk","frame","kind","inpath"])
os.makedirs("outputs", exist_ok=True); L.to_parquet("outputs/inpath_labels.parquet")
covered = set(L.chunk)
print(f"\nlabelled frames: {len(L)}  chunks with actors_data: {len(covered)}")
for k in ("w","v"):
    s = L[L.kind == k]; print(f"  {'walker' if k=='w' else 'vehicle'}: TTC<=3 frames {len(s)}, in-path {s.inpath.sum()} ({s.inpath.mean()*100:.1f}%)")

def events(mask, fr):
    ev, s = [], None
    for i, (m, f) in enumerate(zip(mask, fr)):
        if m and s is None: s = i
        if (not m or i == len(mask)-1) and s is not None:
            e = i if m else i-1; ev.append((s, e)); s = None
    return ev

def evaluate(df, lab_col):
    pos, neg, det = [], [], []
    for c, g in df.groupby("chunk"):
        g = g.sort_values("frame"); th = g.p_call.values; call = g.call.values; L_ = g[lab_col].values
        anylab = g["any_risk"].values; cmd = g.command.values
        for s, e in events(L_.astype(bool), g.frame.values):
            n = e - s + 1; pos.append(th[s:e+1].max()); det.append(call[s:e+1].any())
            cand = np.where((cmd == cmd[s]) & (anylab == 0))[0]
            if len(cand) < n: continue
            for _ in range(3):
                k = rng.integers(0, len(cand) - n + 1); neg.append(th[cand[k:k+n]].max())
    ev_auc = roc_auc_score([1]*len(pos)+[0]*len(neg), pos+neg) if pos and neg else float("nan")
    fr_auc = roc_auc_score(df[lab_col], df.p_call) if df[lab_col].nunique() == 2 else float("nan")
    rate = df[df[lab_col] == 1].call.mean()
    return len(pos), np.mean(det) if det else float("nan"), ev_auc, fr_auc, rate

print("\n== AUROC (event / frame), detection, call rate in label  — chunks with actors_data only")
print(f"{'model':24s} {'label':22s} {'events':>6s} {'det%':>6s} {'evAUC':>6s} {'frAUC':>6s} {'call%':>6s}")
for name, p in MODELS:
    d = pd.read_parquet(p, columns=["chunk","frame","command","p_call","call","ttc_walker","ttc_vehicle"])
    d = d[d.chunk.isin(covered)].copy(); d["frame"] = d.frame.astype(int)
    for k in ("w","v"):
        lk = L[L.kind == k][["chunk","frame","inpath"]].rename(columns={"inpath": f"in_{k}"})
        d = d.merge(lk, on=["chunk","frame"], how="left")
    d["in_w"] = d.in_w.fillna(0).astype(int); d["in_v"] = d.in_v.fillna(0).astype(int)
    d["old_w"] = (d.ttc_walker <= 3).astype(int); d["old_v"] = (d.ttc_vehicle <= 3).astype(int)
    d["any_risk"] = ((d.old_w + d.old_v) > 0).astype(int)
    print(f"{name:24s} overall call {d.call.mean()*100:.1f}%")
    for col, lab in (("old_w","walker TTC<=3 (old)"),("in_w","walker in-path (new)"),("old_v","vehicle TTC<=3 (old)"),("in_v","vehicle in-path (new)")):
        n, det, ea, fa, rt = evaluate(d, col)
        print(f"{'':24s} {lab:22s} {n:6d} {det*100:6.1f} {ea:6.2f} {fa:6.2f} {rt*100:6.1f}")

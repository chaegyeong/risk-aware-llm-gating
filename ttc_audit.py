import pandas as pd, numpy as np, json, os
t = pd.read_parquet("runs/C0d_eval_offval_last_all.parquet")
res = {"walker": [], "vehicle": []}
for c, g in list(t.groupby("chunk"))[:60]:
    raw = f"data/raw/{c}"
    if not os.path.isdir(f"{raw}/actors_data"): continue
    for kind, tp, col in (("walker", 1, "ttc_walker"), ("vehicle", 0, "ttc_vehicle")):
        for f in g[g[col] <= 3].frame.astype(int).sample(frac=1, random_state=0).values[:15]:
            try:
                a = json.load(open(f"{raw}/actors_data/{f:04d}.json"))
                m0, m1 = [json.load(open(f"{raw}/measurements/{x:04d}.json")) for x in (f-1, f+1)]
                m = json.load(open(f"{raw}/measurements/{f:04d}.json"))
            except Exception: continue
            fwd = np.array([m1["x"]-m0["x"], m1["y"]-m0["y"]]); n = np.linalg.norm(fwd)
            if n < 0.05: continue
            fwd /= n; left = np.array([-fwd[1], fwd[0]])
            best = None
            for k, x in a.items():
                if x.get("tpe") != tp: continue
                p = np.array(x["loc"][:2]) - np.array([m["x"], m["y"]]); d = np.linalg.norm(p)
                if d < 1.0: continue
                if best is None or d < best[0]: best = (d, p @ fwd, p @ left)
            if best: res[kind].append(best)
for kind, v in res.items():
    if not v: print(kind, "no data"); continue
    v = np.array(v); lon, lat = v[:, 1], v[:, 2]
    front = (lon > 0) & (lon < 20); inpath = front & (np.abs(lat) < 2.0)
    print(f"{kind:8s} n={len(v):5d}  front {front.mean()*100:5.1f}%  in-path(|lat|<2m) {inpath.mean()*100:5.1f}%  behind {(lon<=0).mean()*100:5.1f}%  side(|lat|>=2m, front) {(front & (np.abs(lat)>=2)).mean()*100:5.1f}%")

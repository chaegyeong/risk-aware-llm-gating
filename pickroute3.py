import json, glob
hz = lambda s: s.get("d_w", 99) < 8 or (s.get("d_b", 99) < 10 and s.get("ttc_b", 99) <= 2)
W = 15  # 사건 시작 전후 창(스텝)
def load(tag):
    out = {}
    for d in sorted(glob.glob(f"runs/cl/{tag}_r[0-2]_p[0-3]_*")):
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        fs = sorted(glob.glob(d + "/steps_*.jsonl"))
        if len(fs) != len(rec): continue
        for f, r in zip(fs, rec):
            S = [json.loads(l) for l in open(f) if l.strip()]; S = [s for s in S if "theta" in s]
            if len(S) < 100: continue
            H = [hz(s) for s in S]; on = [i for i in range(1, len(S)) if H[i] and not H[i-1]]
            if len(on) < 2: continue
            near = set(j for i in on for j in range(max(0, i-W), min(len(S), i+W)))
            calls = [i for i, s in enumerate(S) if s["theta"] > 0.5]
            if not calls: continue
            prec = sum(i in near for i in calls) / len(calls)
            cov = sum(any(abs(i-j) < W for j in calls) for i in on) / len(on)
            out[(r["route_id"], d.split("_r")[-1][:4])] = (len(S), len(on), len(calls), prec, cov, r["scores"]["score_composed"], d)
    return out
B = load("L2ep1u2_short_learned"); G = load("G3ndb_short")
rows = []
for k, g in G.items():
    bs = [v for kb, v in B.items() if kb[0] == k[0]]
    bp = sum(v[3] for v in bs)/len(bs) if bs else float('nan'); bc = sum(v[4] for v in bs)/len(bs) if bs else float('nan')
    rows.append((g[3]*g[4], k[0], k[1], g[0], g[1], g[2], g[3], g[4], bp, bc, g[5], g[6]))
rows.sort(reverse=True)
print(f"{'route':18s} {'run':5s} {'steps':>5s} {'onsets':>6s} {'calls':>5s} {'G prec':>6s} {'G cov':>5s} {'B prec':>6s} {'B cov':>5s} {'DS':>5s}  dir")
for r in rows[:15]: print(f"{r[1]:18s} {r[2]:5s} {r[3]:5d} {r[4]:6d} {r[5]:5d} {r[6]:6.2f} {r[7]:5.2f} {r[8]:6.2f} {r[9]:5.2f} {r[10]:5.0f}  {r[11]}")

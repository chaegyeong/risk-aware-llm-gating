import json, glob
hz = lambda s: s.get("d_w", 99) < 8 or (s.get("d_b", 99) < 10 and s.get("ttc_b", 99) <= 2)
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
            h = [s for s in S if hz(s)]; o = [s for s in S if not hz(s)]
            if len(h) < 30: continue
            ci = sum(s["theta"] > 0.5 for s in h) / len(h); co = sum(s["theta"] > 0.5 for s in o) / max(1, len(o))
            out[(r["route_id"], d.split("_r")[-1][:4])] = (len(S), len(h), ci, co, r["scores"]["score_composed"], d)
    return out
B = load("L2ep1u2_short_learned"); G = load("G3ndb_short")
rows = []
for k, g in G.items():
    bs = [v for kb, v in B.items() if kb[0] == k[0]]
    if not bs: continue
    bi = sum(v[2] for v in bs) / len(bs); bo = sum(v[3] for v in bs) / len(bs)
    rows.append(((g[2] - g[3]) - (bi - bo), k[0], k[1], g[1], g[2], g[3], bi, bo, g[4], g[5]))
rows.sort(reverse=True)
print(f"{'route':18s} {'run':5s} {'hz':>4s} {'G in':>5s} {'G out':>5s} {'B in':>5s} {'B out':>5s} {'G DS':>6s}  dir")
for r in rows[:12]: print(f"{r[1]:18s} {r[2]:5s} {r[3]:4d} {r[4]:5.2f} {r[5]:5.2f} {r[6]:5.2f} {r[7]:5.2f} {r[8]:6.1f}  {r[9]}")

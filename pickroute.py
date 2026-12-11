import json, glob, sys
hz = lambda s: s.get("d_w", 99) < 8 or (s.get("d_b", 99) < 10 and s.get("ttc_b", 99) <= 2)
def load(pat):
    out = {}
    for d in sorted(glob.glob(pat)):
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        fs = sorted(glob.glob(d + "/steps_*.jsonl"))
        if len(fs) != len(rec): continue
        for f, r in zip(fs, rec):
            S = [json.loads(l) for l in open(f) if l.strip()]
            S = [s for s in S if "theta" in s]
            h = [s for s in S if hz(s)]
            out[r["route_id"]] = (len(S), len(h), sum(s["theta"] > 0.5 for s in h), r["scores"]["score_composed"])
    return out
B = load("runs/cl/L2ep1u2vis_short_learned_r0_p1_*")
G = load("runs/cl/G3ndb_short_r[0-2]_p1_*")
print(f"{'route':18s} {'B steps':>8s} {'B hz':>5s} {'B hz_call':>9s} {'B DS':>6s} | {'G hz':>5s} {'G hz_call':>9s} {'G DS':>6s}")
for rt in sorted(B):
    b = B[rt]; g = G.get(rt, (0, 0, 0, float("nan")))
    print(f"{rt:18s} {b[0]:8d} {b[1]:5d} {b[2]:9d} {b[3]:6.1f} | {g[1]:5d} {g[2]:9d} {g[3]:6.1f}")

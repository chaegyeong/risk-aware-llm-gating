import json, glob
W = 10
def runs(tag):
    out = {}
    for d in sorted(glob.glob(f"runs/cl/{tag}_r*_p1_*")):
        try: rec = json.load(open(d+"/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        fs = sorted(glob.glob(d+"/steps_*.jsonl"))
        if len(fs) != len(rec): continue
        for f, r in zip(fs, rec):
            S = [json.loads(l) for l in open(f) if l.strip()]; S = [s for s in S if "theta" in s]
            R = [s.get("ttc_f", 99) <= 3 for s in S]; on = [i for i in range(1, len(S)) if R[i] and not R[i-1]]
            calls = [i for i, s in enumerate(S) if s["theta"] > 0.5]
            cov = sum(any(abs(i-j) <= W for j in calls) for i in on)/len(on) if on else float('nan')
            out.setdefault(r["route_id"], []).append((d.split("/")[-1], r["scores"]["score_route"], len(on), cov, len(calls)/max(1,len(S))))
    return out
B = runs("L2ep1u2vis_short_learned"); G = runs("G3ndbvis2_short")
for rt in sorted(set(B)&set(G)):
    for b in B[rt]:
        for g in G[rt]:
            if abs(b[1]-g[1]) <= 10 and g[2] >= 2:
                print(f"{rt:16s} B {b[0][-12:]} RC{b[1]:4.0f} ev{b[2]} cov{b[3]:.2f} call{b[4]:.2f} | G {g[0][-12:]} RC{g[1]:4.0f} ev{g[2]} cov{g[3]:.2f} call{g[4]:.2f}")

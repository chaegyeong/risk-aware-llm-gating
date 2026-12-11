import json, glob, sys, collections, statistics as st
for run in sys.argv[1:]:
    files = sorted(glob.glob(f"runs/cl/{run}_r*_*/result.json"))
    recs = []
    for f in files:
        try: d = json.load(open(f))
        except Exception: continue
        for r in d.get("_checkpoint", {}).get("records", []):
            inf = {k: len(v) for k, v in r.get("infractions", {}).items() if v}
            recs.append((r["route_id"], r.get("status", "?"), r["scores"]["score_route"], r["scores"]["score_penalty"], inf))
    if not recs: print(f"[{run}] no records ({len(files)} files)"); continue
    n = len(recs); lost = sum(100 - x[2] for x in recs)
    print(f"\n=== {run}: {n} route-runs ({len(files)} files), RC {st.mean(x[2] for x in recs):.1f}, IS {st.mean(x[3] for x in recs):.2f}")
    by = collections.defaultdict(list)
    for x in recs: by[x[1]].append(x[2])
    print("  status: count / meanRC / share of RC loss")
    for k, v in sorted(by.items(), key=lambda kv: -sum(100 - a for a in kv[1])):
        print(f"   {k[:45]:45s} {len(v):4d}  {st.mean(v):5.1f}  {100*sum(100-a for a in v)/max(lost,1e-9):5.1f}%")
    tot = collections.Counter()
    for x in recs: tot.update(x[4])
    print("  infractions per route-run:", ", ".join(f"{k} {v/n:.2f}" for k, v in tot.most_common(8)))
    rr = collections.defaultdict(list)
    for x in recs: rr[x[0]].append(x[2])
    print("  lowest-RC routes:", ", ".join(f"{k}:{st.mean(v):.0f}" for k, v in sorted(rr.items(), key=lambda kv: st.mean(kv[1]))[:6]))

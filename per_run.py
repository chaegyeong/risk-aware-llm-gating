import json, glob, sys, collections, statistics as st
for pre in sys.argv[1:]:
    runs = collections.defaultdict(list)
    for f in glob.glob(f"runs/cl/{pre}_r*_*/result.json"):
        tag = f.split("/")[-2][len(pre)+1:].split("_")[0]          # r0, r1 ...
        for r in json.load(open(f))["_checkpoint"]["records"]:
            s = r["scores"]; runs[tag].append((s["score_composed"], s["score_route"], s["score_penalty"]))
    print(f"\n=== {pre}")
    for tag in sorted(runs):
        v = runs[tag]
        print(f"  {tag}: n={len(v):2d}  DS {st.mean(x[0] for x in v):5.1f}  RC {st.mean(x[1] for x in v):5.1f}  IS {st.mean(x[2] for x in v):.2f}")

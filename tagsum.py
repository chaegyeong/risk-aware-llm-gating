import json, glob, sys, collections
for tag in sys.argv[1:]:
    runs = collections.defaultdict(list)
    for d in glob.glob(f"runs/cl/{tag}_r[0-9]_p*_*"):
        k = d.split(tag + "_r")[1][0]
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        for r in rec: s = r["scores"]; runs[k].append((s["score_composed"], s["score_route"], s["score_penalty"]))
    full = {k: v for k, v in runs.items() if len(v) == 16}
    if not full: print(f"{tag:30s} 완주 런 없음"); continue
    m = [sum(x[i] for v in full.values() for x in v) / (16 * len(full)) for i in range(3)]
    print(f"{tag:30s} 런 {sorted(full)}  DS {m[0]:.1f} / RC {m[1]:.1f} / IS {m[2]:.2f}")

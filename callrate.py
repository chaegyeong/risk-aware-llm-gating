import json, glob, sys
for tag in sys.argv[1:]:
    n = c = 0
    for f in glob.glob(f"runs/cl/{tag}_r[012]_p*_*/steps_*.jsonl"):
        for l in open(f):
            x = json.loads(l)
            if "theta" in x: n += 1; c += x["theta"] > 0.5
    print(f"{tag:28s} steps {n:8d}  call {100*c/max(n,1):5.1f}%")

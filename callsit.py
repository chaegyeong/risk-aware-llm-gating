import json, glob, re, sys
NAV = re.compile(r'lane|\b(left|right)\b', re.I)
hz = lambda s: s.get("d_w", 99) < 8 or (s.get("d_b", 99) < 10 and s.get("ttc_b", 99) <= 2)
for tag in sys.argv[1:]:
    cnt = {k: [0, 0] for k in ("normal", "nav", "hazard", "all")}
    for d in sorted(glob.glob(f"runs/cl/{tag}_r[0-2]_p[0-9]_*")):
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        files = sorted(glob.glob(d + "/steps_*.jsonl"))
        if len(files) != len(rec): continue
        for f in files:
            for l in open(f):
                if not l.strip(): continue
                s = json.loads(l)
                if "theta" not in s: continue
                c = s["theta"] > 0.5
                ks = ["all"]
                if hz(s): ks.append("hazard")
                if NAV.search(s.get("inst") or ""): ks.append("nav")
                if len(ks) == 1: ks.append("normal")
                for k in ks: cnt[k][0] += 1; cnt[k][1] += c
    r = {k: 100 * v[1] / max(v[0], 1) for k, v in cnt.items()}
    print(f"{tag:26s} all {r['all']:5.1f}%  평소 {r['normal']:5.1f}%  지시 {r['nav']:5.1f}%  근접위험 {r['hazard']:5.1f}% (n={cnt['hazard'][0]})  근접/평소 {r['hazard']/max(r['normal'],1e-9):.2f}배")

import glob, json, os, re, sys
rid, run, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(tag):
    best = {}
    for d in glob.glob("runs/cl/%s_r%s_p[0-9]_*" % (tag, run)):
        m = re.search(r"_p(\d)_(\d+)$", d)
        if m and (m.group(1) not in best or int(m.group(2)) > best[m.group(1)][0]): best[m.group(1)] = (int(m.group(2)), d)
    for _, d in best.values():
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            if str(r.get("route_id")).endswith("_" + rid):
                S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if "theta" in s]
                return S, r
    return None, None
mean = lambda x: sum(x) / max(1, len(x))
maxseg = None
for tag in tags[::-1]:
    S, r = load(tag)
    if S is None: print("== %s: 없음" % tag); continue
    segs, cur = [], [S[0]]
    for s in S[1:]:
        if s.get("inst") == cur[0].get("inst"): cur.append(s)
        else: segs.append(cur); cur = [s]
    segs.append(cur)
    if maxseg is None: maxseg = len(segs) + 2
    print("\n== %s r%s | R%s | RC %.1f | %s | 구간 %d개" % (tag, run, rid, r["scores"]["score_route"], r["status"], len(segs)))
    print(" #   t0-t1(s)    n  p_call  call%  spd  steer  θ부를때  지시문")
    for i, g in enumerate(segs[:maxseg]):
        print("%2d %5.0f-%-5.0f %4d  %.2f   %3.0f   %4.1f %+5.2f  %.2f   %s" % (i, g[0]["t"], g[-1]["t"], len(g), mean([s.get("p_call", 0) for s in g]),
              100 * mean([1.0 if s.get("theta", 0) > 0 else 0.0 for s in g]), mean([s.get("speed", 0) for s in g]), mean([s.get("steer", 0) for s in g]), mean([s["theta"] for s in g if s.get("theta", 0) > 0] or [0]), str(g[0].get("inst"))[:70]))

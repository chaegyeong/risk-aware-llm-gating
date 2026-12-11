import glob, json
def events(S, gap=0.5):
    ev, cur = [], None
    for s in S:
        if s.get("risk"):
            if cur and s["t"] - cur[1] <= gap: cur[1] = s["t"]
            else:
                if cur: ev.append(cur)
                cur = [s["t"], s["t"]]
    if cur: ev.append(cur)
    return ev
for tag in ["L2ep1u2_short_learned", "G3ndb_short", "SG_short"]:
    n = hit = hit2 = 0; dur = []
    for d in glob.glob("runs/cl/%s_r[0-2]_p[0-9]_*" % tag):
        rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if "theta" in s]
            calls = [s["t"] for s in S if float(s["theta"]) > 0]
            calls2 = [s["t"] for s in S if float(s["theta"]) > 0 and float(s.get("p_call", 1)) <= 0.5]
            for a, b in events(S):
                n += 1; dur.append(b - a)
                hit += any(a - 1.0 <= t <= b for t in calls)
                hit2 += any(a - 1.0 <= t <= b for t in calls2)
    dur.sort()
    print("%-24s 위험 사건 %4d (길이 중앙값 %.1fs) | LLM 호출이 있었던 사건 %5.1f%% | 그중 위험 헤드만 부른 사건 %4.1f%%" % (tag, n, dur[len(dur)//2], 100*hit/n, 100*hit2/n))

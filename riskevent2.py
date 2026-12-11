import glob, json
def events(S, cond, gap=0.5):
    ev, cur = [], None
    for s in S:
        if cond(s):
            if cur and s["t"] - cur[1] <= gap: cur[1] = s["t"]
            else:
                if cur: ev.append(cur)
                cur = [s["t"], s["t"]]
    if cur: ev.append(cur)
    return ev
T = 3.0
KIND = {"보행자": lambda s: s.get("ttc_w", 1e9) <= T,
        "자전거": lambda s: s.get("ttc_b", 1e9) <= T,
        "차량":   lambda s: s.get("ttc", 1e9) <= T and s.get("ttc_b", 1e9) > T,
        "risk 플래그 전체": lambda s: bool(s.get("risk"))}
for tag, name in [("L2ep1u2_short_learned", "재현 learned"), ("G3ndb_short", "이중 게이트"), ("SG_short", "단일 게이트")]:
    cnt = {k: [0, 0] for k in KIND}
    for d in glob.glob("runs/cl/%s_r[0-2]_p[0-9]_*" % tag):
        rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if "theta" in s]
            calls = [s["t"] for s in S if float(s["theta"]) > 0]
            for k, c in KIND.items():
                for a, b in events(S, c):
                    cnt[k][0] += 1; cnt[k][1] += any(a - 1.0 <= t <= b for t in calls)
    print("%-10s " % name + "  ".join("%s %5.1f%% (%d건)" % (k, 100 * h / n if n else float("nan"), n) for k, (n, h) in cnt.items()))

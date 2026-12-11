import glob, json, re
TURN = re.compile(r"\b(left|right)\b|lane|junction|intersection|roundabout|exit", re.I)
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
KIND = {"보행자 개입": lambda s: s.get("ttc_w", 1e9) <= T,
        "자전거 개입": lambda s: s.get("ttc_b", 1e9) <= T,
        "차량 위험 개입": lambda s: s.get("ttc", 1e9) <= T and s.get("ttc_b", 1e9) > T}
print("%-10s | %-16s | %-16s | %-16s | 교차로 구간 호출률" % ("", *KIND))
for tag, name in [("L2ep1u2_short_learned", "재현 learned"), ("G3ndb_short", "이중 게이트"), ("SG_short", "단일 게이트")]:
    cnt = {k: [0, 0] for k in KIND}; jn = jc = 0
    for d in glob.glob("runs/cl/%s_r[0-2]_p[0-9]_*" % tag):
        rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if "theta" in s]
            calls = [s["t"] for s in S if float(s["theta"]) > 0]
            for k, c in KIND.items():
                for a, b in events(S, c):
                    cnt[k][0] += 1; cnt[k][1] += any(a - 1.0 <= t <= b for t in calls)
            for s in S:
                if TURN.search(str(s.get("inst"))): jn += 1; jc += float(s["theta"]) > 0
    cell = lambda n, h: ("%5.1f%% (%d건)" % (100 * h / n, n)) if n else "없음 (0건)"
    print("%-10s | %-16s | %-16s | %-16s | %5.1f%%" % (name, *[cell(*cnt[k]) for k in KIND], 100 * jc / jn))

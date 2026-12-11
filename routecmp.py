import glob, json, os, re, sys, collections
tags = sys.argv[1:]
AB = [("Completed","C"),("timed out","T"),("deviated","D"),("blocked","B")]
def ab(s):
    for k, v in AB:
        if k in s: return v
    return "O"
res = {}
for tag in tags:
    best = {}
    for d in glob.glob("runs/cl/%s_r[0-9]_p[0-9]_*" % tag):
        m = re.search(r"_r(\d)_p(\d)_(\d+)$", d)
        if not m: continue
        k = (m.group(1), m.group(2))
        if k not in best or int(m.group(3)) > best[k][0]: best[k] = (int(m.group(3)), d)
    per = collections.defaultdict(lambda: {"rc": [], "ds": [], "st": []})
    for _, d in best.values():
        for f in glob.glob(d + "/*.json") + glob.glob(d + "/*/*.json"):
            try: j = json.load(open(f))
            except Exception: continue
            for r in j.get("_checkpoint", {}).get("records", []):
                sc = r.get("scores", {})
                p = per[str(r.get("route_id"))]
                p["rc"].append(sc.get("score_route", 0)); p["ds"].append(sc.get("score_composed", 0)); p["st"].append(ab(r.get("status", "")))
    res[tag] = per
    print("%s: 폴더 %d, 루트 %d" % (tag, len(best), len(per)))
m = lambda x: sum(x) / len(x) if x else float("nan")
routes = sorted(res[tags[0]], key=lambda r: m(res[tags[-1]][r]["rc"]) - m(res[tags[0]][r]["rc"]))
print("\nRC 평균 / 종료사유(C완주 T시간초과 D이탈 B막힘 O기타), 마지막 열 = %s - %s" % (tags[-1], tags[0]))
print("%-18s" % "route" + "".join("%-22s" % t[:20] for t in tags) + "diff")
for r in routes:
    row = "%-18s" % r.replace("RouteScenario_", "R")
    for t in tags:
        p = res[t][r]; row += "%-22s" % ("%5.1f %s" % (m(p["rc"]), "".join(sorted(p["st"]))))
    print(row + "%+6.1f" % (m(res[tags[-1]][r]["rc"]) - m(res[tags[0]][r]["rc"])))

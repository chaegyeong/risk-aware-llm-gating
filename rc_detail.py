import json, glob, collections, statistics as st, re
RUNS = ["C0d_short_fast", "C0d_short_llm", "C0d_short_learned", "C2_short_learned"]
def recs(run):
    for f in sorted(glob.glob(f"runs/cl/{run}_r*_*/result.json")):
        try: d = json.load(open(f))
        except Exception: continue
        for r in d.get("_checkpoint", {}).get("records", []):
            yield f.split("/")[-2], r
def short(s): return re.sub(r"\s+", " ", s)[:110]

print("################ 1) RouteScenario_24 ################")
for run in RUNS:
    for tag, r in recs(run):
        if not r["route_id"].endswith("_24"): continue
        m = r.get("meta", {}); rc = r["scores"]["score_route"]
        print(f"\n[{tag}] {r.get('status','?')}  RC {rc:.1f}  game {m.get('duration_game',0):.0f}s  len {m.get('route_length',0):.0f}m")
        for k, v in r.get("infractions", {}).items():
            for s in v: print(f"   {k}: {short(s)}")

print("\n################ 2) timed-out runs ################")
for run in RUNS:
    rows = []
    for tag, r in recs(run):
        if "timed out" not in r.get("status", ""): continue
        m = r.get("meta", {}); rc = r["scores"]["score_route"]
        L, T = m.get("route_length", 0), m.get("duration_game", 0)
        v = (L * rc / 100) / T if T else 0
        inf = {k: len(x) for k, x in r.get("infractions", {}).items() if x}
        objs = [re.search(r"type=([\w\.]+)", s).group(1) for s in r.get("infractions", {}).get("collisions_layout", []) if re.search(r"type=([\w\.]+)", s)]
        rows.append((r["route_id"].split("_")[-1], rc, v, inf, objs))
    if not rows: continue
    print(f"\n=== {run}: {len(rows)} timeouts, mean RC at timeout {st.mean(x[1] for x in rows):.1f}, mean speed {st.mean(x[2] for x in rows):.2f} m/s")
    cat = collections.Counter()
    for _, rc, v, inf, _ in rows:
        if inf.get("collisions_layout"): cat["layout collision"] += 1
        elif inf.get("collisions_vehicle") or inf.get("collisions_pedestrian"): cat["vehicle/ped collision"] += 1
        elif inf.get("red_light"): cat["red light only"] += 1
        else: cat["no collision (slow/stopped)"] += 1
    print("  category:", dict(cat))
    print("  layout object types:", collections.Counter(o for x in rows for o in x[4]).most_common(5))
    print("  route  RC   v(m/s)  infractions")
    for rid, rc, v, inf, _ in sorted(rows, key=lambda x: x[1]):
        print(f"   {rid:>4s} {rc:5.1f}  {v:5.2f}   {inf}")

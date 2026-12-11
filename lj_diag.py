import json, glob, re, collections
NAV = re.compile(r'\b(left|right)\b|lane|exit|roundabout', re.I)
def runs(tag):
    out = {}
    for d in sorted(glob.glob(f"runs/cl/{tag}_r[0-2]_p[0-3]_*")):
        rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            S = [json.loads(l) for l in open(f) if l.strip()]; S = [s for s in S if "theta" in s]
            out.setdefault(r["route_id"], []).append((r, S))
    return out
L = runs("L2ep1u2_short_learned")
for tag in ["B3_short_llm", "LJep0_short_llm"]:
    X = runs(tag); seg = collections.Counter(); obj = collections.Counter(); stall_turn = stall_other = n = 0
    print(f"== {tag}")
    for rt, lst in X.items():
        best_l = max(r["scores"]["score_route"] for r, _ in L.get(rt, [({"scores": {"score_route": 0}}, [])]))
        for r, S in lst:
            if r["scores"]["score_route"] >= 99 or best_l < 99 or not S: continue
            n += 1; tail = S[-100:]
            turn = sum(bool(NAV.search(str(s.get("inst") or ""))) for s in tail) > len(tail) / 2
            seg["turn" if turn else "straight"] += 1
            st = sum(s.get("speed", 1) < .1 for s in S) / len(S)
            if turn: stall_turn += st
            else: stall_other += st
            for k, v in r["infractions"].items():
                for e in v:
                    m = re.search(r"type=([\w.]+)", e); obj[(k.replace("collisions_", ""), m.group(1).split(".")[0] if m else "-")] += 1
            print(f"  {rt:18s} RC {r['scores']['score_route']:5.1f} last-seg {'TURN' if turn else 'straight':8s} stopped {100*st:4.0f}%  last-inst: {str(tail[-1].get('inst'))[:60]}")
    print(f"  failed routes {n}: {dict(seg)}  | infractions by type: {dict(obj)}")

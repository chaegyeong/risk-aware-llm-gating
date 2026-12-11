import json, glob, sys
R = sys.argv[1:] or ['RouteScenario_50', 'RouteScenario_55', 'RouteScenario_66']
for t in ['L2ep1u2_short_learned', 'D1su2_short_select']:
    for d in sorted(glob.glob(f'runs/cl/{t}_r[012]_p[0-9]_*')):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        files = sorted(glob.glob(d + '/steps_*.jsonl'))
        if len(files) != len(rec): print('  [skip 짝 불일치]', d.split('/')[-1], len(files), len(rec)); continue
        for f, r in zip(files, rec):
            if r['route_id'] not in R: continue
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
            segs, run = [], []
            for j, s in enumerate(S + [{'speed': 99}]):
                if s.get('speed', 99) < 0.2: run.append(j); continue
                if len(run) >= 200: segs.append((run[0], run[-1]))
                run = []
            out = []
            for a, b in segs:
                pre = S[max(0, a - 100):a] or [S[a]]; m = S[a]
                out.append(f"[{a}~{b}] d_w={m.get('d_w')} d_b={m.get('d_b')} ttc={m.get('ttc')} "
                           f"직전call={sum(x['theta'] > 0.5 for x in pre)/len(pre):.2f} "
                           f"직전sel={sum(x.get('p_sel', -1) > 0.5 for x in pre)/len(pre):.2f}")
            print(f"{t[:5]} {d.split('_')[-1]} {r['route_id']} RC {r['scores']['score_route']:.0f} {r['status']}")
            for o in out: print('     ', o)

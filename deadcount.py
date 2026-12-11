import json, glob, collections
for t in ['L2ep1u2_short_learned', 'G2u2b_short', 'G3u2b_short', 'G3nd_short']:
    n = 0; routes = collections.Counter()
    for d in glob.glob(f'runs/cl/{t}_r[012]_p[0-9]_*'):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        files = sorted(glob.glob(d + '/steps_*.jsonl'))
        if len(files) != len(rec): continue
        for f, r in zip(files, rec):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
            run = []
            for s in S + [{'speed': 99}]:
                if s.get('speed', 99) < 0.2: run.append(s); continue
                if len(run) >= 100 and sum(x['theta'] > 0.5 for x in run) / len(run) >= 0.9:
                    n += 1; routes[f"{r['route_id'].split('_')[-1]}(RC{r['scores']['score_route']:.0f})"] += 1
                run = []
    print(f'{t:24s} 교착 {n}건 |', dict(routes))

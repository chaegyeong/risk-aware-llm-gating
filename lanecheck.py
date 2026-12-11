import json, glob, collections
for t in ['L2ep1u2_short_learned', 'G3nd_short']:
    per = collections.Counter(); st = collections.defaultdict(list); flips = 0; n = 0
    for d in glob.glob(f'runs/cl/{t}_r[0-2]_p[0-9]_*'):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        for r in rec:
            k = r['route_id'].split('_')[-1]
            per[k] += len(r['infractions'].get('outside_route_lanes', [])) + len(r['infractions'].get('collisions_layout', []))
        for f in glob.glob(d + '/steps_*.jsonl'):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
            for a, b in zip(S, S[1:]):
                key = ('위험' if b.get('risk') else '평소') + ('+호출' if b['theta'] > 0.5 else '')
                st[key].append(abs(b.get('steer', 0)))
                n += 1; flips += abs(b.get('steer', 0) - a.get('steer', 0)) > 0.3
    print(f'== {t}  조향 급변(|Δsteer|>0.3) {flips/n*1000:.1f}/1000스텝')
    for k in sorted(st): v = st[k]; print(f'   {k:8s} n={len(v):6d}  |steer| 평균 {sum(v)/len(v):.3f}  >0.3 비율 {sum(x > 0.3 for x in v)/len(v):.3f}')
    print('   침범+구조물 루트별:', {k: v for k, v in sorted(per.items(), key=lambda x: -x[1])[:6]})

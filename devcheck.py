import json, glob, collections
for t in ['L2ep1u2_short_learned', 'D1su2_short_select', 'G2u2_short', 'G2su2_short_select']:
    n = 0; call = sel = 0.0; insts = collections.Counter()
    for d in glob.glob(f'runs/cl/{t}_r[012]_p[0-9]_*'):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        files = sorted(glob.glob(d + '/steps_*.jsonl'))
        if len(files) != len(rec): continue
        for f, r in zip(files, rec):
            if 'deviated' not in r['status']: continue
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s][-200:]
            if not S: continue
            n += 1
            call += sum(x['theta'] > 0.5 for x in S) / len(S)
            sel += sum(x.get('p_sel', -1) > 0.5 for x in S) / len(S)
            insts[str(S[-1].get('inst'))[:40]] += 1
    k = max(n, 1)
    print(f'{t:24s} 이탈 {n}건 | 직전 호출 {call/k:.2f} | 직전 위험adapter {sel/k:.2f}')
    for s, c in insts.most_common(4): print('      ', c, s)

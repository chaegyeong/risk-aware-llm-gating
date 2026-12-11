import json, glob, sys, collections, re
tags = sys.argv[1:] or ['L2ep1u2_short_learned', 'G2u2b_short']
for t in tags:
    byrun = collections.defaultdict(dict)
    for d in glob.glob(f'runs/cl/{t}_r[0-9]_p[0-9]_*'):
        r = re.search(r'_r(\d)_p\d_', d).group(1)
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        for x in rec: byrun[r][x['route_id']] = x['scores']
    print(f'== {t}')
    for r in sorted(byrun):
        S = byrun[r].values(); n = len(S)
        ds = sum(s['score_composed'] for s in S) / n; rc = sum(s['score_route'] for s in S) / n; is_ = sum(s['score_penalty'] for s in S) / n
        low = sorted((s['score_route'], k.split('_')[-1]) for k, s in byrun[r].items())[:3]
        print(f'  r{r}  루트 {n:2d}  DS {ds:5.1f}  RC {rc:5.1f}  IS {is_:.3f}  | RC 최저 3루트: ' + ', '.join(f'RS{k}={v:.0f}' for v, k in low))

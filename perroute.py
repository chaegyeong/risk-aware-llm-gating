import json, glob, re, collections
def load(t):
    R = collections.defaultdict(dict)
    for d in glob.glob(f'runs/cl/{t}_r[0-2]_p[0-9]_*'):
        r = re.search(r'_r(\d)_p\d_', d).group(1)
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        for x in rec: R[x['route_id']][r] = x['scores']['score_route']
    return R
B, G = load('L2ep1u2_short_learned'), load('G3nd_short')
print('루트      B r0  r1  r2 | G2u2b r0  r1  r2 | 평균차')
for k in sorted(B, key=lambda k: int(k.split('_')[-1])):
    b = [B[k].get(r, float('nan')) for r in '012']; g = [G.get(k, {}).get(r, float('nan')) for r in '012']
    print(f"{k.split('_')[-1]:>5}  " + ' '.join(f'{v:4.0f}' for v in b) + ' | ' + ' '.join(f'{v:4.0f}' for v in g) + f' | {sum(g)/3 - sum(b)/3:+5.1f}')

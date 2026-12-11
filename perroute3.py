import json, glob, collections, sys
def load(t):
    R = collections.defaultdict(list)
    for d in glob.glob(f'runs/cl/{t}_r[0-2]_p[0-9]_*'):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        for x in rec: R[x['route_id']].append(x['scores'])
    return R
A, B = load(sys.argv[1]), load(sys.argv[2])
m = lambda L, k: sum(s[k] for s in L) / len(L)
print(f"{'루트':>4} | {'DS':>11} | {'RC':>11} | {'IS':>13}   ({sys.argv[1][:6]} → {sys.argv[2][:6]})")
for k in sorted(A, key=lambda k: int(k.split('_')[-1])):
    if k not in B: continue
    a, b = A[k], B[k]
    print(f"{k.split('_')[-1]:>4} | {m(a,'score_composed'):4.0f} → {m(b,'score_composed'):4.0f} | {m(a,'score_route'):4.0f} → {m(b,'score_route'):4.0f} | {m(a,'score_penalty'):.2f} → {m(b,'score_penalty'):.2f}")

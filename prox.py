# 돌발 근접 반응 분석 (closed-loop hazard) — 계산 노드에서 실행:
#   srun -p debug_ugrad -c 4 --mem=16G --time=00:20:00 python3 prox.py
# 위험 근접: 보행자 < 8 m, 또는 이륜차 < 10 m & TTC <= 2 s
# steps_*.jsonl 수 == result.json 루트 수인 폴더만 사용. 재실행 폴더는 루트 많은 쪽.
import json, glob, re, collections, random
import os; BASE = tuple(os.environ.get('BASE', 'L2ep1/learned').split('/'))
def hz(x): return x['d_w'] < 8 or (x['d_b'] < 10 and x['ttc_b'] <= 2)
D = collections.defaultdict(lambda: collections.defaultdict(dict)); bad = []
for d in glob.glob('runs/cl/*_hazard_*_r[0-9]_p[0-9]_*'):
    m = re.search(r'/(\w+?)_hazard_(\w+?)_r(\d)_p(\d)_\d+$', d)
    if not m or m.group(1) in ['L2ep0']+__import__('sys').argv[1:]: continue
    try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
    except Exception: rec = []
    fs = sorted(glob.glob(d + '/steps_*.jsonl'))
    if rec and len(fs) == len(rec) + 1: fs = fs[:len(rec)]   # 마지막(미기록) 루트만 제외
    if not rec or len(fs) != len(rec): bad.append((d.split('/')[-1], len(fs), len(rec))); continue
    out = []
    for f, r in zip(fs, rec):
        L = [json.loads(l) for l in open(f)]
        if not L or 'd_w' not in L[0]: continue
        s = r['scores']; inf = r['infractions']
        o = dict(ds=s['score_composed'], is_=s['score_penalty'],
                 ped=len(inf.get('collisions_pedestrian', [])), veh=len(inf.get('collisions_vehicle', [])),
                 call_all=sum(x['theta'] > 0.5 for x in L) / len(L), hz=0)
        H = [i for i, x in enumerate(L) if hz(x)]
        if H:
            i0 = H[0]; t0 = L[i0]['t']; W = [x for x in L[i0:] if x['t'] <= t0 + 3]
            b = [x['t'] - t0 for x in L[i0:] if x['brake'] > 0.5 and x['t'] <= t0 + 3]
            o.update(hz=1, dmin=min(min(L[i]['d_w'], L[i]['d_b']) for i in H),
                     ttc=min(10.0, min(min(L[i]['ttc_w'], L[i]['ttc_b']) for i in H)),
                     v0=L[i0]['speed'], dv=L[i0]['speed'] - min(x['speed'] for x in W),
                     lat=b[0] if b else 3.0, call_hz=sum(L[i]['theta'] > 0.5 for i in H) / len(H))
            o['close3'] = float(o['dmin'] < 3)
        out.append((r['route_id'], o))
    k = (m.group(1), m.group(2)); r_, p = m.group(3), m.group(4)
    if len(out) >= len(D[k][r_].get(p, [])): D[k][r_][p] = out
print('제외 폴더 (steps≠루트, 진행 중이거나 크래시):', len(bad))
for b in bad: print('   ', b)
print('\n== 런 상태')
for k in sorted(D):
    print('  %-16s' % '/'.join(k), ' '.join('r%s:%d' % (r, sum(len(v) for v in D[k][r].values())) for r in sorted(D[k])), '(완전 = 56)')
R = {}
for k in D:
    acc = collections.defaultdict(list)
    for r in D[k].values():
        for v in r.values():
            for rid, o in v: acc[rid].append(o)
    R[k] = acc
keys = sorted(R); common = set.intersection(*[set(R[k]) for k in keys])
def rmean(k, rid, f, hz_only):
    X = [o[f] for o in R[k][rid] if (o['hz'] or not hz_only) and f in o]
    return sum(X) / len(X) if X else None
HZ = [rid for rid in common if all(rmean(k, rid, 'dmin', True) is not None for k in keys)]
print('\n공통 루트 %d, 그중 모든 설정에서 위험 근접이 생긴 루트 %d' % (len(common), len(HZ)))
F = [('ds', 'DS', 0), ('is_', 'IS', 0), ('ped', '보행자충돌/루트', 0), ('veh', '차량충돌/루트', 0), ('call_all', '전체 호출률', 0),
     ('call_hz', '근접 호출률', 1), ('dmin', '최소거리 m', 1), ('ttc', '최소TTC s', 1), ('close3', '3m이내 비율', 1),
     ('v0', '근접 시작속도', 1), ('dv', '3초 감속', 1), ('lat', '제동지연 s', 1)]
print('\n%-16s' % '설정' + ''.join('%14s' % n for _, n, _ in F))
for k in keys:
    row = []
    for f, n, h in F:
        rs = HZ if h else common
        v = [rmean(k, rid, f, h) for rid in rs]; v = [x for x in v if x is not None]
        row.append(sum(v) / len(v) if v else float('nan'))
    print('%-16s' % '/'.join(k) + ''.join('%14.3f' % x for x in row))
if BASE in R:
    print('\n== %s 대비 차이 (루트 짝비교, 부트스트랩 95%% CI; CI가 0을 안 걸치면 유의 *)' % '/'.join(BASE))
    random.seed(0)
    for k in keys:
        if k == BASE: continue
        print(' ', '/'.join(k))
        for f, n, h in F:
            rs = HZ if h else common
            dd = [rmean(k, rid, f, h) - rmean(BASE, rid, f, h) for rid in rs
                  if rmean(k, rid, f, h) is not None and rmean(BASE, rid, f, h) is not None]
            if len(dd) < 5: continue
            bs = sorted(sum(random.choice(dd) for _ in dd) / len(dd) for _ in range(2000))
            mu = sum(dd) / len(dd); lo, hi = bs[50], bs[1949]
            print('    %-14s %+8.3f  [%+.3f, %+.3f] %s n=%d' % (n, mu, lo, hi, '*' if lo > 0 or hi < 0 else '', len(dd)))

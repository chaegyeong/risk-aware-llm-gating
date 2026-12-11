import json, glob, collections
def load(t):
    R = collections.defaultdict(list)
    for d in glob.glob(f'runs/cl/{t}_r[012]_p[0-9]_*'):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        for r in rec:
            st = r['status'].replace('Failed - Agent ', '').replace('Failed', 'other')
            R[r['route_id']].append((r['scores']['score_route'], st))
    return R
base = load('L2ep1u2_short_learned')
for t in ['L2ep1u2_short_learned', 'G2u2b_short', 'G3u2b_short', 'G3nd_short', 'G3nds_short_select']:
    X = load(t); rids = [k for k in base if k in X]
    loss = collections.Counter(); cnt = collections.Counter()
    for k in rids:
        for rc, st in X[k]:
            loss[st] += (100 - rc) / len(X[k]) / len(rids); cnt[st] += 1
    tot = sum(loss.values())
    print(f'{t:24s} 평균 RC {100 - tot:5.1f} | 손실 내역', {s: round(v, 1) for s, v in loss.most_common()}, '| 건수', dict(cnt))

import os
import json,glob,re,collections,random
def load(tag):
    R=collections.defaultdict(list)
    for d in glob.glob(f'runs/cl/{tag}_r[{os.environ.get("RUNS","0-9")}]_p[0-9]_*'):
        try: rec=json.load(open(d+'/result.json'))['_checkpoint']['records']
        except Exception: continue
        for r in rec: R[r['route_id']].append(r['scores'])
    return R
import os; base=load(os.environ.get('BASE','L2ep1_short_learned')); random.seed(0)
for tag in os.environ['TAGS'].split(','):
    X=load(tag); rids=[k for k in base if k in X]; print('==',tag,'vs',os.environ.get('BASE'),'| 루트',len(rids))
    for f,n in (('score_composed','DS'),('score_route','RC'),('score_penalty','IS')):
        d=[sum(s[f] for s in X[k])/len(X[k])-sum(s[f] for s in base[k])/len(base[k]) for k in rids]
        bs=sorted(sum(random.choice(d) for _ in d)/len(d) for _ in range(4000))
        mu=sum(d)/len(d); lo,hi=bs[100],bs[3899]
        print('   %-3s %+7.3f  [%+.3f, %+.3f] %s'%(n,mu,lo,hi,'*' if lo>0 or hi<0 else ''))

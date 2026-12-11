import json,glob,re,collections,random
def hz(x): return x['d_w']<8 or (x['d_b']<10 and x['ttc_b']<=2)
def load(tag):
    R=collections.defaultdict(list)
    for d in glob.glob(f'runs/cl/{tag}_r*_p*_*'):
        try: rec=json.load(open(d+'/result.json'))['_checkpoint']['records']
        except Exception: continue
        fs=sorted(glob.glob(d+'/steps_*.jsonl'))
        if len(fs)==len(rec)+1: fs=fs[:len(rec)]
        if len(fs)!=len(rec): continue
        for f,r in zip(fs,rec):
            L=[json.loads(l) for l in open(f)]; H=[x for x in L if hz(x)]
            if H: R[r['route_id']].append(sum(x['theta']>0.5 for x in H)/len(H))
    return {k:sum(v)/len(v) for k,v in R.items()}
base=load('L2ep1_short_learned'); random.seed(0)
for tag in ('D1_short_force','S1_short_learned'):
    X=load(tag); rids=[k for k in base if k in X]
    d=[X[k]-base[k] for k in rids]; bs=sorted(sum(random.choice(d) for _ in d)/len(d) for _ in range(4000))
    print('%-20s 위험근접 루트 %d | 호출률 차이 %+.3f  [%+.3f, %+.3f] %s'%(tag,len(d),sum(d)/len(d),bs[100],bs[3899],'*' if bs[100]>0 else ''))

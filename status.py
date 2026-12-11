import json,glob,re,collections,math
R=collections.defaultdict(dict)   # (tag,bench,mode) -> run -> {split: records}
for d in glob.glob('runs/cl/*_r[0-9]_p[0-9]_*'):
    m=re.search(r'/(\w+?)_(short|hazard)_(\w+?)_r(\d)_p(\d)_\d+$',d)
    if not m: continue
    try: rec=json.load(open(d+'/result.json'))['_checkpoint']['records']
    except Exception: rec=[]
    k=m.group(1,2,3); r,p=m.group(4),m.group(5)
    old=R[k].setdefault(r,{}).get(p,[])
    if len(rec)>=len(old): R[k][r][p]=rec          # 재실행 폴더가 있으면 루트 많은 쪽
FULL={'short':16,'hazard':56}
print('== 런 상태 (루트 수, 모자란 split 표시)')
for k in sorted(R):
    for r in sorted(R[k]):
        n=sum(len(v) for v in R[k][r].values()); short=[p for p in '0123' if len(R[k][r].get(p,[]))==0]
        print('%-28s r%s 루트 %2d/%d %s'%('_'.join(k),r,n,FULL[k[1]],('빈 split '+','.join(short)) if short else ''))
print('\n== Short (16루트 다 찬 런만)')
for k in sorted(x for x in R if x[1]=='short'):
    runs=[sum(v.values(),[]) for v in R[k].values()]; runs=[x for x in runs if len(x)==16]
    if not runs: continue
    f=lambda s:[sum(r['scores'][s] for r in x)/16 for x in runs]; ds=f('score_composed'); n=len(ds); mu=sum(ds)/n
    sd=math.sqrt(sum((v-mu)**2 for v in ds)/(n-1)) if n>1 else float('nan')
    print('%-24s 런 %d | DS %5.1f ± %4.1f RC %5.1f IS %.2f'%('_'.join(k),n,mu,sd,sum(f('score_route'))/n,sum(f('score_penalty'))/n))
print('\n== hazard (모든 설정 공통 루트, 루트별 평균)')
S={k:collections.defaultdict(list) for k in R if k[1]=='hazard' and k[0]!='L2ep0'}
for k in S:
    for v in R[k].values():
        for rec in v.values():
            for r in rec: S[k][r['route_id']].append(r)
if S:
    common=set.intersection(*[set(v) for v in S.values()]); print('공통 루트',len(common))
    for k in sorted(S):
        A=[r for rid in common for r in S[k][rid]]; c=collections.Counter()
        for r in A:
            for kk,v in r['infractions'].items(): c[kk]+=len(v)
        m=lambda s:sum(sum(x['scores'][s] for x in S[k][rid])/len(S[k][rid]) for rid in common)/len(common)
        print('%-24s 런·루트 %3d | DS %5.1f RC %5.1f IS %.2f | 루트당 보행자 %.3f 차량 %.3f 신호 %.3f'%('_'.join(k),len(A),
              m('score_composed'),m('score_route'),m('score_penalty'),c['collisions_pedestrian']/len(A),c['collisions_vehicle']/len(A),c['red_light']/len(A)))

import json,glob,re,collections
R=collections.defaultdict(lambda: collections.defaultdict(list))
for d in glob.glob('runs/cl/*_short_*_r[0-9]_p[0-9]_*'):
    m=re.search(r'/(\w+?)_short_(\w+?)_r(\d)_p\d_\d+$',d)
    if not m: continue
    try: R[m.group(1)+'/'+m.group(2)][m.group(3)]+=json.load(open(d+'/result.json'))['_checkpoint']['records']
    except Exception: pass
for d in glob.glob('runs/cl/C0d_short_learned_r[0-5]_1*'):     # C0d 는 런마다 폴더 하나
    try: R['C0d/learned'][d]=json.load(open(d+'/result.json'))['_checkpoint']['records']
    except Exception: pass
print('%-22s %3s | %-22s | %s'%('설정','런','최고 런 DS / RC / IS','평균 DS'))
for k in sorted(R):
    runs=[v for v in R[k].values() if len(v)==16]
    if not runs: continue
    s=[(sum(r['scores']['score_composed'] for r in v)/16,sum(r['scores']['score_route'] for r in v)/16,sum(r['scores']['score_penalty'] for r in v)/16) for v in runs]
    b=max(s); print('%-22s %3d | %5.1f / %5.1f / %.2f     | %5.1f'%(k,len(s),*b,sum(x[0] for x in s)/len(s)))

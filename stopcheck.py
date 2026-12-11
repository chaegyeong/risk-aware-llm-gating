import json, glob
f0 = sorted(glob.glob('runs/cl/D1su2_short_select_r0_p0_*/steps_*.jsonl'))[0]
print('keys:', sorted(json.loads(open(f0).readline())))
for t in ['L2ep1u2_short_learned', 'D1su2_short_select']:
    seg = 0; sel = 0.0; thr = 0.0; brk = 0.0
    for d in glob.glob(f'runs/cl/{t}_r[012]_p[0-9]_*'):
        for f in sorted(glob.glob(d + '/steps_*.jsonl')):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
            run = []
            for s in S + [{'speed': 99}]:
                if s.get('speed', 99) < 0.2: run.append(s); continue
                if len(run) >= 200:
                    seg += 1; n = len(run)
                    sel += sum(x.get('p_sel', -1) > 0.5 for x in run) / n
                    thr += sum(x.get('throttle', 0) for x in run) / n
                    brk += sum(x.get('brake_p', 0) > 0.5 for x in run) / n
                run = []
    k = max(seg, 1)
    print(f'{t:24s} 긴 정지 {seg}개 | 위험 adapter 켜짐 {sel/k:.2f} | 평균 스로틀 {thr/k:.2f} | LLM 제동 {brk/k:.2f}')

import json, glob, re
LANE = re.compile(r'lane', re.I); TURN = re.compile(r'\b(left|right)\b', re.I)
for t in ['L2ep1u2_short_learned', 'G2u2_short']:
    n = lane = turn = 0; c_all = c_lane = c_turn = 0
    for f in glob.glob(f'runs/cl/{t}_r[012]_p[0-9]_*/steps_*.jsonl'):
        for s in (json.loads(l) for l in open(f) if l.strip()):
            if 'theta' not in s: continue
            i = str(s.get('inst') or ''); k = s['theta'] > 0.5
            n += 1; c_all += k
            if LANE.search(i): lane += 1; c_lane += k
            elif TURN.search(i): turn += 1; c_turn += k
    print(f'{t:24s} 호출 {c_all/n:.3f} | 차선변경 지시 {lane/n:.3f} (그 안 호출 {c_lane/max(lane,1):.3f}) | 회전 지시 {turn/n:.3f} (그 안 호출 {c_turn/max(turn,1):.3f})')
    print(' ' * 26, f'차선변경만 보호 시 호출 {(c_all - c_lane + lane)/n:.3f} | 회전까지 보호 시 {(c_all - c_lane - c_turn + lane + turn)/n:.3f}')

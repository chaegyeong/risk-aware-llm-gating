import json, glob, re, sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
NAV = re.compile(r'lane|\b(left|right)\b', re.I)
def load(tag, route):
    for d in sorted(glob.glob(f"runs/cl/{tag}_r{os.environ.get('SEL_'+tag,'*')}_p*_*")):
        rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        for f, r in zip(sorted(glob.glob(d + '/steps_*.jsonl')), rec):
            if r['route_id'] == route:
                S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
                return S, f.replace('steps_', 'frames_').replace('.jsonl', ''), r['scores']['score_route']
def segs(S, c):
    out, st = [], None
    for s in S:
        if c(s) and st is None: st = s['t']
        if not c(s) and st is not None: out.append((st, s['t'])); st = None
    if st is not None: out.append((st, S[-1]['t']))
    return out
def frame(fdir, step):
    fs = glob.glob(fdir + '/*.jpg')
    return Image.open(min(fs, key=lambda p: abs(int(os.path.basename(p)[:6]) - step))) if fs else None
near = lambda s: min(s.get('d_w', 1e9), s.get('d_b', 1e9))
isnav = lambda s: bool(NAV.search(str(s.get('inst') or '')))
FR = lambda s: s.get('ttc_f', s.get('ttc', 1e9)) <= 3.0                                   # figure risk: front TTC <= 3 s
NR = lambda s: s.get('d_w', 1e9) < 8 or (s.get('d_b', 1e9) < 10 and s.get('ttc_b', 1e9) <= 2)  # table near-risk
def moments(S, gap, skip=''):
    M, last = [(S[0], 'Start')], None
    for s in S:
        i = str(s.get('inst') or '')
        if i != last and NAV.search(i): M.append((s, 'Lane change' if 'lane' in i.lower() else 'Turning'))
        last = i
    for a, b in segs(S, FR):
        if b - a < 1 * S[0].get('_sc', 1): continue
        m = min((s for s in S if a <= s['t'] <= b), key=lambda s: s.get('ttc_f', s.get('ttc', 1e9)))
        kind = 'pedestrian' if m.get('d_w', 1e9) < 8 else 'bicycle' if m.get('d_b', 1e9) < 10 else 'vehicle'
        M.append((m, f"Risk: {kind} ahead (TTC {m.get('ttc_f', m.get('ttc', 1e9)):.1f} s)"))
    cs = segs(S, lambda s: s['theta'] <= .5 and not FR(s) and not NR(s) and near(s) > 15 and not isnav(s))
    if cs:
        a, b = max(cs, key=lambda x: x[1] - x[0]); M.append((min(S, key=lambda s: abs(s['t'] - (a + b) / 2)), 'Cruising'))
    pr = lambda l: 0 if l == 'Start' else 1 if l.startswith('Risk') else 3 if l == 'Cruising' else 2
    M.sort(key=lambda x: (pr(x[1]), x[0]['t'])); out = []
    for m in M:
        if len(out) < 7 and all(abs(m[0]['t'] - o[0]['t']) > gap for o in out): out.append(m)
    rng = [tuple(map(float, r.split('-'))) for r in skip.split(',') if '-' in r]
    out = [m for m in out if not any(a <= m[0]['t'] <= b for a, b in rng)]
    if os.environ.get('NOCRUISE', '1') == '1': out = [m for m in out if m[1] != 'Cruising']
    return sorted(out, key=lambda x: x[0]['t'])
route = sys.argv[1] if len(sys.argv) > 1 else 'RouteScenario_79'
rows = [('Baseline (reproduced AdaDrive)', os.environ.get('BASE', 'L2ep1u2vis_short_learned')), ('Ours (Risk Connector-W, τ = 0.40)', os.environ.get('OURS', 'G3ndbvis_short'))]
D = [load(tag, route) for _, tag in rows]
if os.environ.get('NORM', '1') == '1':
    for S, _, _ in D:
        a, b = S[0]['t'], S[-1]['t']
        for s in S: s['t'] = (s['t'] - a) / (b - a)
        S[0]['_sc'] = 1.0 / (b - a)
Tm = max(S[-1]['t'] - S[0]['t'] for S, _, _ in D)
fig, axes = plt.subplots(2, 1, figsize=(11, 6.6))
fig.subplots_adjust(left=.02, right=.98, top=.95, bottom=.06, hspace=.25)
for ax, (title, tag), (S, fdir, rc) in zip(axes, rows, D):
    t0 = S[0]['t']; T = S[-1]['t'] - t0
    ax.set_autoscale_on(False); ax.set_xlim(-.04 * Tm, Tm * 1.06); ax.set_ylim(-1.2, 1.2); ax.axis('off')
    ax.annotate('', xy=(T, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='#444441', lw=1.2))
    ax.text(T, .14, f'end (RC {rc:.0f}%)', ha='center', fontsize=7, color='#444441')
    for cond, col in ((lambda s: s['theta'] > .5 and FR(s), '#C0392B'), (lambda s: s['theta'] > .5 and not FR(s) and isnav(s), '#A0A0A0'), (lambda s: s['theta'] > .5 and not FR(s) and not isnav(s), '#2C3E50')):
        for a, b in segs(S, cond): ax.add_patch(plt.Rectangle((a - t0, -.06), max(b - a, .15 * S[0].get('_sc', 1)), .12, color=col))
    calls = [s for s in S if s['theta'] > .5]; nc = max(len(calls), 1)
    fr_c = sum(FR(s) for s in calls) / nc * 100; nav_c = sum((not FR(s)) and isnav(s) for s in calls) / nc * 100
    ev = segs(S, FR); hit = sum(any(x['theta'] > .5 and a - 1 * S[0].get('_sc', 1) <= x['t'] <= b + 1 * S[0].get('_sc', 1) for x in S) for a, b in ev)
    for a, b in ev:
        if not any(x['theta'] > .5 and a - 1 * S[0].get('_sc', 1) <= x['t'] <= b + 1 * S[0].get('_sc', 1) for x in S): ax.text((a + b) / 2 - t0, -.24, '×', ha='center', va='center', fontsize=9, color='#C0392B', fontweight='bold')
    for a, b in segs(S, FR): ax.add_patch(plt.Rectangle((a - t0, -.14), max(b - a, .15 * S[0].get('_sc', 1)), .05, color='#D85A30'))
    for k, (s, lab) in enumerate(moments(S, .07 * Tm, os.environ.get('SKIP_' + tag, ''))):
        x = s['t'] - t0; up = k % 2 == 0; y = .58 if up else -.62
        im = frame(fdir, s['step'])
        if im is not None: ax.add_artist(AnnotationBbox(OffsetImage(im, zoom=.2), (x, y), xycoords='data', frameon=False, annotation_clip=False))
        ax.text(x, y + (.45 if up else -.45), lab, ha='center', va='center', fontsize=8)
        ax.plot([x, x], [.08 if up else -.16, y - .32 if up else y + .32], color='#B4B2A9', lw=.6)
    R = [s for s in S if FR(s)]; N = [s for s in S if NR(s)]
    rcall = sum(s['theta'] > .5 for s in R) / max(len(R), 1) * 100
    ncall = sum(s['theta'] > .5 for s in N) / max(len(N), 1) * 100
    ax.set_title(f'{title}   LLM calls {len(calls) / len(S) * 100:.0f}%   risk events called {hit}/{len(ev)}', fontsize=9, loc='left')
fig.text(.5, .01, 'LLM call: red = during risk, grey = during turning/lane-change instruction, navy = other     × = risk event without call     orange: risk (front actor, TTC <= 3 s)     x: normalized route time (0 = start, 1 = end)', ha='center', fontsize=8)
fig.savefig(f'figs/fig7f_{route}.pdf'); fig.savefig(f'figs/fig7f_{route}.png', dpi=200)
print('saved', route)

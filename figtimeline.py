import json, glob, re, sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
NAV = re.compile(r'lane|\b(left|right)\b', re.I)
def load(tag, route):
    for d in sorted(glob.glob(f'runs/cl/{tag}_r*_p*_*')):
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
def moments(S):
    M, last = [(S[0], 'Start')], None
    for s in S:
        i = str(s.get('inst') or '')
        if i != last and NAV.search(i): M.append((s, 'Lane change' if 'lane' in i.lower() else 'Turning'))
        last = i
    for a, b in segs(S, lambda s: bool(s.get('risk'))):
        if b - a < 1: continue
        m = min(S, key=lambda s: abs(s['t'] - (a + b) / 2))
        M.append((m, 'Risk: ' + ('pedestrian' if m.get('ttc_w', 1e9) <= m.get('ttc_b', 1e9) else 'vehicle')))
    cs = segs(S, lambda s: s['theta'] <= .5 and not s.get('risk') and not NAV.search(str(s.get('inst') or '')))
    if cs:
        a, b = max(cs, key=lambda x: x[1] - x[0]); M.append((min(S, key=lambda s: abs(s['t'] - (a + b) / 2)), 'Cruising'))
    M.sort(key=lambda x: x[0]['t']); T = S[-1]['t'] - S[0]['t']; out = []
    for m in M:
        if not out or m[0]['t'] - out[-1][0]['t'] > .07 * T: out.append(m)
    return out[:7]
route = sys.argv[1] if len(sys.argv) > 1 else 'RouteScenario_55'
rows = [('Baseline (reproduced AdaDrive)', 'L2ep1u2vis_short_learned'), ('Ours (risk-aware gate + role separation)', 'G3ndbvis_short')]
fig, axes = plt.subplots(2, 1, figsize=(11, 6.6))
for ax, (title, tag) in zip(axes, rows):
    S, fdir, rc = load(tag, route); t0 = S[0]['t']; T = S[-1]['t'] - t0
    ax.annotate('', xy=(T * 1.03, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='#444441', lw=1.2))
    for a, b in segs(S, lambda s: s['theta'] > .5): ax.add_patch(plt.Rectangle((a - t0, -.06), max(b - a, .15), .12, color='#2C3E50'))
    for a, b in segs(S, lambda s: bool(s.get('risk'))): ax.add_patch(plt.Rectangle((a - t0, -.14), max(b - a, .15), .05, color='#D85A30'))
    for k, (s, lab) in enumerate(moments(S)):
        x = s['t'] - t0; up = k % 2 == 0; y = .58 if up else -.62
        im = frame(fdir, s['step'])
        if im is not None: ax.add_artist(AnnotationBbox(OffsetImage(im, zoom=.2), (x, y), frameon=False))
        ax.text(x, y + (.45 if up else -.45), lab, ha='center', va='center', fontsize=8)
        ax.plot([x, x], [.08 if up else -.16, y - .32 if up else y + .32], color='#B4B2A9', lw=.6)
    ax.set_title(f'{title}   LLM calls {sum(s["theta"] > .5 for s in S) / len(S) * 100:.0f}%   RC {rc:.0f}', fontsize=9, loc='left')
    ax.set_xlim(-.04 * T, T * 1.06); ax.set_ylim(-1.2, 1.2); ax.axis('off')
fig.text(.5, .01, 'dark bar: LLM call     orange bar: risk (TTC ≤ 3 s)', ha='center', fontsize=8)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig('figs/fig_activation_timeline_'+route+'.pdf'); fig.savefig('figs/fig_activation_timeline_'+route+'.png', dpi=200)
print('saved', route)

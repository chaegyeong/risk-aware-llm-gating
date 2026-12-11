import json, glob, re, os, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image
plt.rcParams['font.family'] = 'serif'
NAVY, ORANGE = '#2E4A62', '#E07B39'
def load(tag, route):
    for d in sorted(glob.glob(f"runs/cl/{tag}_r{os.environ.get('SEL_'+tag,'*')}_p*_*")):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        for f, r in zip(sorted(glob.glob(d + '/steps_*.jsonl')), rec):
            if r['route_id'] == route:
                S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
                return S, f.replace('steps_', 'frames_').replace('.jsonl', ''), r['scores']['score_route']
    sys.exit(f'not found: {tag} {route}')
def frame(fdir, step):
    fs = glob.glob(fdir + '/*.jpg')
    if not fs: return None
    im = Image.open(min(fs, key=lambda p: abs(int(os.path.basename(p)[:6]) - step))).convert('RGB')
    c = float(os.environ.get('CROP', '1.0'))
    if c < 1: w, h = im.size; cw, ch = w * c, h * c; x0 = (w - cw) / 2; y0 = h * .52 - ch / 2; im = im.crop((int(x0), int(max(0, y0)), int(x0 + cw), int(min(h, y0 + ch))))
    return im
def segs(S, c):
    out, st = [], None
    for i, s in enumerate(S):
        if c(s) and st is None: st = i
        if not c(s) and st is not None: out.append((st, i - 1)); st = None
    if st is not None: out.append((st, len(S) - 1))
    return out
ttc = lambda s: s.get('ttc_f', s.get('ttc', 1e9))
FR = lambda s: ttc(s) <= float(os.environ.get('RISK_TTC', '3.0'))
CALL = lambda s: s['theta'] > .5
route = sys.argv[1]
rows = [(os.environ.get('TITLE_A', 'Reproduced AdaDrive'), os.environ['BASE']),
        (os.environ.get('TITLE_B', 'Ours (Risk Connector-W)'), os.environ['OURS'])]
K = int(os.environ.get('MAXN', '7')); iw = float(os.environ.get('IMGW', '.088'))
fig, axes = plt.subplots(2, 1, figsize=(13, 7.4))
fig.subplots_adjust(left=.02, right=.98, top=.93, bottom=.08, hspace=.38)
for k, (ax, (title, tag)) in enumerate(zip(axes, rows)):
    S, fdir, rc = load(tag, route); t0 = S[0]['t']; T = S[-1]['t'] - t0
    X = lambda s: (s['t'] - t0) / T
    bb = ax.get_position(); W_in = bb.width * fig.get_figwidth(); H_in = bb.height * fig.get_figheight()
    ax.set_autoscale_on(False); ax.set_xlim(-.02, 1.04); ax.set_ylim(-H_in / 2, H_in / 2); ax.axis('off')
    ih = iw / 1.06 * W_in * .75                      # image height in inches (= y units)
    ax.annotate('', xy=(1.0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='#333', lw=1.6, mutation_scale=18))
    for i0, i1 in segs(S, CALL): ax.add_patch(Rectangle((X(S[i0]), -.07), max(X(S[i1]) - X(S[i0]), .003), .14, color=NAVY, lw=0, zorder=2))
    ev = segs(S, FR)
    for i0, i1 in ev: ax.add_patch(Rectangle((X(S[i0]), -.17), max(X(S[i1]) - X(S[i0]), .003), .045, color=ORANGE, lw=0))
    pass
    hit = sum(any(CALL(s) and S[i0]['t'] - 1 <= s['t'] <= S[i1]['t'] + 1 for s in S) for i0, i1 in ev)
    cands = [(0, S[0], 'Start')]
    for i0, i1 in segs(S, CALL):
        seg = S[i0:i1 + 1]; rk = [s for s in S if seg[0]['t'] - 1 <= s['t'] <= seg[-1]['t'] + 1 and FR(s)]
        if rk:
            bk = [x for x in S if seg[0]['t'] - 1 <= x['t'] <= seg[-1]['t'] + 1 and (x.get('ttc_b', 1e9) <= 3 or x.get('d_b', 1e9) < 15)]
            if bk: m = min(bk, key=lambda x: x.get('d_b', 1e9)); kind = 'bicycle'
            else: m = min(rk, key=ttc); kind = 'vehicle'
            cands.append((1, m, f'Close {kind} (TTC {min(ttc(m), m.get("ttc_b", 1e9)):.1f} s)')); continue
        if seg[-1]['t'] - seg[0]['t'] < .5: continue
        m = max(seg, key=lambda s: abs(s.get('steer', 0)))
        inst = str(seg[0].get('inst') or '').lower()
        if abs(m.get('steer', 0)) > float(os.environ.get('STEER', '.15')): cands.append((2, m, 'Turning'))
        elif 'lane' in inst: cands.append((2, seg[len(seg) // 2], 'Lane change'))
        else: cands.append((3, seg[len(seg) // 2], 'Cruising'))
    cands = [c for c in cands if c[0] != 1]
    for i0, i1 in ev:
        lo_t, hi_t = S[i0]['t'] - 1, S[i1]['t'] + 1
        if not any(CALL(x) and lo_t <= x['t'] <= hi_t for x in S): continue
        win = S[i0:i1 + 1]
        bk = [x for x in win if x.get('ttc_b', 1e9) <= 3 or x.get('d_b', 1e9) < 15]
        kind = 'bicycle' if bk else 'vehicle'
        m = min(bk, key=lambda x: min(ttc(x), x.get('ttc_b', 1e9))) if bk else min(win, key=ttc)
        cands.append((1, m, f'{kind.capitalize()} ahead'))
    if os.environ.get('MISSED', '0') == '1':
        for i0, i1 in ev:
            if not any(CALL(x) and S[i0]['t'] - 1 <= x['t'] <= S[i1]['t'] + 1 for x in S):
                m = min(S[i0:i1 + 1], key=ttc); kind = 'bicycle' if m.get('d_b', 1e9) < 12 else 'vehicle'
                cands.append((1, m, f'Risk: {kind} (no call)'))
    sp = iw * float(os.environ.get('SP', '.55')); chosen = []
    for c in sorted([c for c in cands if c[0] <= 1], key=lambda c: c[1]['t']):
        if all(abs(X(c[1]) - X(o[1])) >= sp for o in chosen): chosen.append(c)
    for bi in range(K):
        lo, hi = bi / K, (bi + 1) / K
        if any(lo <= X(o[1]) < hi for o in chosen): continue
        cb = [c for c in cands if c[0] >= 2 and (lo <= X(c[1]) < hi or (bi == K - 1 and X(c[1]) >= hi)) and all(abs(X(c[1]) - X(o[1])) >= sp for o in chosen)]
        if cb: chosen.append(min(cb, key=lambda c: (c[0], c[1]['t'])))
    chosen.sort(key=lambda c: c[1]['t'])
    out, last = [], {1: -9, -1: -9}
    for j, (pr, sm, lab) in enumerate(chosen):
        x = X(sm); xc = min(max(x, iw / 2), 1.0 - iw / 2)
        pref = (1, -1) if j % 2 == 0 else (-1, 1)
        side = next((sd for sd in pref if xc - last[sd] >= iw * 1.04), None)
        if side is None:
            if pr != 1: continue
            side = min(pref, key=lambda sd: last[sd]); xc = max(xc, last[side] + iw * 1.04)
        last[side] = xc; out.append((sm, lab, x, xc, side))
    for s, lab, x, xc, side in out:
        yc = side * (.22 + ih / 2)
        im = frame(fdir, s['step'])
        if im is not None: ax.imshow(im, extent=(xc - iw / 2, xc + iw / 2, yc - ih / 2, yc + ih / 2), aspect='auto', zorder=3)
        ax.plot([x, xc], [side * .08, yc - side * ih / 2], color='#999', lw=.8, zorder=1)
        ax.text(xc, yc + side * (ih / 2 + .1), lab, ha='center', va='center', fontsize=10)
    rate = sum(CALL(s) for s in S) / len(S) * 100
    NAVRE = re.compile(r'lane|\b(left|right)\b', re.I); ncall = max(1, sum(CALL(x) for x in S))
    navc = 100 * sum(CALL(x) and not FR(x) and bool(NAVRE.search(str(x.get('inst') or ''))) for x in S) / ncall
    ax.set_title(f'({chr(97 + k)}) {title}     LLM calls {rate:.0f}%     risk events called {hit}/{len(ev)}     calls during turning instr. {navc:.0f}%', loc='left', fontsize=12)
fig.legend(handles=[Patch(color=NAVY, label='LLM call'), Patch(color=ORANGE, label='risk interval (front actor, TTC ≤ ' + os.environ.get('RISK_TTC', '3') + ' s)')],
           loc='lower center', ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, .005))
fig.savefig(f'figs/fig7clean_{route}.pdf'); fig.savefig(f'figs/fig7clean_{route}.png', dpi=220)
print('saved', route)

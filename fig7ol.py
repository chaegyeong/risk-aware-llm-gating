import pandas as pd, numpy as np, tarfile, io, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image
plt.rcParams['font.family'] = 'serif'
c = os.environ.get('CHUNK', 'routes_town06_short_w12_10_14_20_32_33')
tarp = os.environ.get('TAR', f'/data/leecg1219/vlmgate/vis_raw/data/Town06/{c}.tar.gz')
TAU_B, TAU_G = .5, float(os.environ.get('TAU', '.458726'))
NAVCMD = set(int(x) for x in os.environ.get('NAVCMD', '1,2,5,6').split(','))
cols = ['chunk', 'frame', 'p_call', 'ped_present', 'ttc_walker', 'd_walker', 'ttc_vehicle', 'd_vehicle', 'is_junction', 'command']
G = pd.read_parquet('runs/G3_eval_offval_last_all.parquet', columns=cols); G = G[G.chunk == c]
B = pd.read_parquet('runs/L2_eval_offval_ep1_all.parquet', columns=['chunk', 'frame', 'p_call']); B = B[B.chunk == c]
d = G.merge(B, on=['chunk', 'frame'], suffixes=('_g', '_b')).sort_values('frame').reset_index(drop=True)
print('command counts', d.command.value_counts().to_dict())
d['nav'] = d.command.isin(NAVCMD)
d['ped'] = (d.ped_present > 0) & (d.ttc_walker <= 3)
d['veh'] = (d.ttc_vehicle <= float(os.environ.get('VTTC', '0'))) & ~d.nav & (d.is_junction == 0)      # 기본: 보행자 위험만
d['risk'] = d.ped | d.veh
d['call_b'] = d.p_call_b > TAU_B
d['call_g'] = np.where(d.nav & (os.environ.get('NAVDUAL', '1') == '1'), d.p_call_b > TAU_B, d.p_call_g > TAU_G)
d['x'] = (d.frame - d.frame.min()) / (d.frame.max() - d.frame.min())
def segs(m):
    out, st = [], None
    for i, v in enumerate(m):
        if v and st is None: st = i
        if not v and st is not None: out.append((st, i - 1)); st = None
    if st is not None: out.append((st, len(m) - 1))
    return out
ev = segs(d.risk.values)
K, iw = int(os.environ.get('MAXN', '8')), float(os.environ.get('IMGW', '.085'))
def pick(col):
    cands = [(0, 0, 'Start')]
    for i0, i1 in ev:
        if d[col].iloc[max(0, i0 - 5):i1 + 6].any():
            j = d.iloc[i0:i1 + 1].d_walker.fillna(1e9).idxmin(); cands.append((1, j, 'Pedestrian ahead' if d.ped.iloc[j] else 'Vehicle ahead'))
    for i0, i1 in segs(d[col].values):
        if i1 - i0 < int(os.environ.get('MINSEG', '0')) or d.risk.iloc[i0:i1 + 1].any(): continue
        j = (i0 + i1) // 2; seg = d.iloc[i0:i1 + 1]
        lab = 'Turning' if (seg.nav.any() or seg.is_junction.any()) else 'Cruising'
        cands.append((2 if lab == 'Turning' else 3, j, lab))
    sp = iw * 1.05; chosen = []
    for c_ in sorted([c_ for c_ in cands if c_[0] <= 1], key=lambda c_: (c_[0], -float(d.ped.iloc[c_[1]]), c_[1])):
        if len(chosen) < int(os.environ.get('MAXRISK', '6')) and all(abs(d.x.iloc[c_[1]] - d.x.iloc[o[1]]) >= sp / 2 for o in chosen): chosen.append(c_)
    for bi in range(K):
        lo, hi = bi / K, (bi + 1) / K
        if any(lo <= d.x.iloc[o[1]] < hi for o in chosen): continue
        cb = [c_ for c_ in cands if c_[0] >= 2 and lo <= d.x.iloc[c_[1]] < hi and all(abs(d.x.iloc[c_[1]] - d.x.iloc[o[1]]) >= sp for o in chosen)]
        if cb: chosen.append(min(cb))
    T = int(os.environ.get('NPHOTO', '8'))
    for c_ in sorted(cands, key=lambda c_: (c_[0], c_[1])):
        if len(chosen) >= T: break
        if c_ not in chosen and all(abs(d.x.iloc[c_[1]] - d.x.iloc[o[1]]) >= sp / 2 for o in chosen): chosen.append(c_)
    return sorted(chosen[:T], key=lambda c_: c_[1])
rows = [('Reproduced AdaDrive', 'call_b'), ('Ours (Risk Connector-W)', 'call_g')]
picks = {col: pick(col) for _, col in rows}
need = {int(d.frame.iloc[j]) for col in picks for _, j, _ in picks[col]}
imgs = {}
with tarfile.open(tarp, 'r:gz') as tf:
    for m in tf:
        b = os.path.basename(m.name)
        if '/rgb_full/' in m.name and b[:-4].isdigit() and int(b[:-4]) in need:
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'); w, h = im.size
            im = im.crop((0, 0, w, h // 4)) if h >= 2 * w else im
            cr = float(os.environ.get('CROP', '.75')); W, H = im.size; im = im.crop((int(W * (1 - cr) / 2), int(H * (1 - cr) * .6), int(W * (1 + cr) / 2), int(H * (1 - cr) * .6 + H * cr)))
            imgs[int(b[:-4])] = im
            if len(imgs) == len(need): break
NAVY, ORANGE = '#2E4A62', '#E07B39'
fig, axes = plt.subplots(2, 1, figsize=(13, 7.4)); fig.subplots_adjust(left=.02, right=.98, top=.93, bottom=.08, hspace=.38)
for k, (ax, (title, col)) in enumerate(zip(axes, rows)):
    bb = ax.get_position(); W_in = bb.width * fig.get_figwidth(); H_in = bb.height * fig.get_figheight()
    ax.set_autoscale_on(False); ax.set_xlim(-.02, 1.04); ax.set_ylim(-H_in / 2, H_in / 2); ax.axis('off')
    ih = iw * W_in * .75 / 1.06
    ax.annotate('', xy=(1.0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='#333', lw=1.6, mutation_scale=18))
    for i0, i1 in segs(d[col].values): ax.add_patch(Rectangle((d.x.iloc[i0], -.07), max(d.x.iloc[i1] - d.x.iloc[i0], .003), .14, color=NAVY, lw=0, zorder=2))
    last = {1: -9, -1: -9}
    for n, (pr, j, lab) in enumerate(picks[col]):
        x = d.x.iloc[j]; xc = min(max(x, iw / 2), 1 - iw / 2); pref = (1, -1) if n % 2 == 0 else (-1, 1)
        side = next((s for s in pref if xc - last[s] >= iw * 1.04), None)
        if side is None:
            if pr > 1: continue
            side = min(pref, key=lambda s: last[s]); xc = max(xc, last[side] + iw * 1.04)
        last[side] = xc; yc = side * (.22 + ih / 2); im = imgs.get(int(d.frame.iloc[j]))
        if im is not None: ax.imshow(im, extent=(xc - iw / 2, xc + iw / 2, yc - ih / 2, yc + ih / 2), aspect='auto', zorder=3)
        ax.plot([x, xc], [side * .08, yc - side * ih / 2], color='#999', lw=.8, zorder=1)
        ax.text(xc, yc + side * (ih / 2 + .1), lab, ha='center', va='center', fontsize=10)
    rate = d[col].mean() * 100
    hit = sum(d[col].iloc[max(0, i0 - 5):i1 + 6].any() for i0, i1 in ev)
    ax.set_title(f'({chr(97 + k)}) {title}     LLM calls {rate:.0f}%     risk events called {hit}/{len(ev)}', loc='left', fontsize=12)
fig.legend(handles=[Patch(color=NAVY, label='LLM call')], loc='lower center', ncol=1, frameon=False, fontsize=10, bbox_to_anchor=(.5, .005))
fig.savefig('figs/fig7ol.pdf'); fig.savefig('figs/fig7ol.png', dpi=220); print('saved')

import pandas as pd, tarfile, io, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
plt.rcParams['font.family'] = 'serif'
c = os.environ.get('CHUNK', 'routes_town06_short_w12_10_14_20_32_33')
tarp = os.environ.get('TAR', f'/data/leecg1219/vlmgate/vis_raw/data/Town06/{c}.tar.gz')
f0, f1 = int(os.environ.get('F0', '480')), int(os.environ.get('F1', '760'))
PH = [int(x) for x in os.environ.get('PH', '510,546,552,620,700,722').split(',')]
cols = ['chunk', 'frame', 'p_call', 'ped_present', 'ttc_walker', 'd_walker']
G = pd.read_parquet('runs/G3_eval_offval_last_all.parquet', columns=cols); G = G[G.chunk == c]
B = pd.read_parquet('runs/L2_eval_offval_ep1_all.parquet', columns=['chunk', 'frame', 'p_call']); B = B[B.chunk == c]
d = G.merge(B, on=['chunk', 'frame'], suffixes=('_g', '_b')).sort_values('frame')
d = d[(d.frame >= f0) & (d.frame <= f1)].copy(); d['t'] = (d.frame - f0) / 10.0
d['risk'] = (d.ped_present > 0) & (d.ttc_walker <= 3)
need = {f'{c}/rgb_full/{p:04d}.jpg': p for p in PH}; imgs = {}
with tarfile.open(tarp, 'r:gz') as tf:
    for m in tf:
        if m.name in need:
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB')
            if not imgs: im.save('figs/rgbfull_sample.jpg'); print('rgb_full size', im.size)
            w, h = im.size
            if h >= 2 * w: im = im.crop((0, 0, w, h // 4))          # 세로로 4장 붙은 형식이면 맨 위(전방)만
            imgs[need[m.name]] = im
            if len(imgs) == len(need): break
NAVY, GREY, ORANGE = '#2E4A62', '#9CA3AF', '#E07B39'
fig = plt.figure(figsize=(12, 6.2)); gs = fig.add_gridspec(2, len(PH), height_ratios=[1, 1.35], hspace=.32, wspace=.04)
for i, p in enumerate(PH):
    a = fig.add_subplot(gs[0, i]); a.axis('off')
    if p in imgs: a.imshow(imgs[p])
    row = d.loc[(d.frame - p).abs().idxmin()]
    lab = f't = {(p - f0) / 10:.1f} s'
    if row.ped_present > 0 and row.d_walker == row.d_walker and row.d_walker < 15: lab += f'\npedestrian {row.d_walker:.1f} m'
    a.set_title(lab, fontsize=9)
ax = fig.add_subplot(gs[1, :])
rf = d[d.risk].t.tolist(); segs = []
for t in rf:
    if segs and t - segs[-1][1] <= .25: segs[-1][1] = t
    else: segs.append([t, t])
for a_, b_ in segs: ax.axvspan(a_ - .15, b_ + .15, color=ORANGE, alpha=.25, lw=0)
ax.plot(d.t, d.p_call_b, color=GREY, lw=1.8, label='Reproduced AdaDrive gate')
ax.plot(d.t, d.p_call_g, color=NAVY, lw=2.0, label='Ours (Risk Connector-W)')
ax.axhline(.459, color=NAVY, ls='--', lw=.8); ax.text(d.t.max(), .47, 'call threshold (ours)', ha='right', fontsize=8, color=NAVY)
for p in PH: ax.axvline((p - f0) / 10, color='#DDD', lw=.6, zorder=0)
ax.set_xlim(0, d.t.max()); ax.set_ylim(-.02, 1.0); ax.set_xlabel('time (s)'); ax.set_ylabel('gate score $p_{call}$')
ax.spines[['top', 'right']].set_visible(False)
h, l = ax.get_legend_handles_labels(); h.append(Patch(color=ORANGE, alpha=.4)); l.append('pedestrian approaching (TTC ≤ 3 s)')
ax.legend(h, l, loc='upper right', fontsize=9, frameon=False)
fig.savefig('figs/fig_ped_openloop.pdf', bbox_inches='tight'); fig.savefig('figs/fig_ped_openloop.png', dpi=220, bbox_inches='tight')
print('saved')

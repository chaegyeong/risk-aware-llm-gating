import json, glob, re, sys, collections
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch; from matplotlib.lines import Line2D
NAV = re.compile(r'lane|\b(left|right)\b', re.I)
def runs(tag, r='[0-2]'):
    out = {}
    for d in sorted(glob.glob(f'runs/cl/{tag}_r{r}_p[0-9]_*')):
        try: rec = json.load(open(d + '/result.json'))['_checkpoint']['records']
        except Exception: continue
        files = sorted(glob.glob(d + '/steps_*.jsonl'))
        if len(files) != len(rec): continue
        for f, x in zip(files, rec):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
            out[(d.split('_r')[-1][0], x['route_id'])] = (S, x['scores']['score_route'])
    return out
B, G = runs('L2ep1u2_short_learned'), runs('G3nd_short')
sit = lambda s: 'risk' if s.get('risk') else ('nav' if NAV.search(str(s.get('inst') or '')) else 'normal')
rate = {}
for name, R in [('Baseline', B), ('Ours', G)]:
    c = collections.Counter(); n = collections.Counter()
    for S, _ in R.values():
        for s in S: k = sit(s); n[k] += 1; c[k] += s['theta'] > 0.5
    rate[name] = {k: c[k] / max(n[k], 1) * 100 for k in ('normal', 'nav', 'risk')}
    print(name, {k: f'{v:.1f}% (n={n[k]})' for k, v in rate[name].items()})
fig, ax = plt.subplots(figsize=(4.2, 2.6)); xs = range(3); w = 0.36
for i, (name, col) in enumerate([('Baseline', '#B4B2A9'), ('Ours', '#534AB7')]):
    ax.bar([x + (i - .5) * w for x in xs], [rate[name][k] for k in ('normal', 'nav', 'risk')], w, color=col, label=name)
ax.set_xticks(list(xs)); ax.set_xticklabels(['Normal', 'Turn / lane change', 'Risk (TTC≤3 s)'], fontsize=8)
ax.set_ylabel('LLM call rate (%)', fontsize=8); ax.legend(fontsize=7, frameon=False); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('figs/fig_call_by_situation.pdf'); fig.savefig('figs/fig_call_by_situation.png', dpi=200)
route = sys.argv[1] if len(sys.argv) > 1 else max(
    (sum(bool(s.get('risk')) for s in G[k][0]), k[1]) for k in G if k[0] == '0' and k in B and B[k][1] >= 90 and G[k][1] >= 90)[1]
print('timeline route:', route, '| RC', B[('0', route)][1], G[('0', route)][1])
fig, axes = plt.subplots(2, 1, figsize=(7, 3.8))
for ax, (title, (S, rc), col) in zip(axes, [('Baseline (reproduced AdaDrive)', B[('0', route)], '#5F5E5A'), ('Ours (risk-aware + role separation)', G[('0', route)], '#534AB7')]):
    t = [s['t'] for s in S]; v = [s['speed'] for s in S]
    for i in range(len(S) - 1):
        k = sit(S[i])
        if k != 'normal': ax.axvspan(t[i], t[i + 1], color='#F0997B' if k == 'risk' else '#B5D4F4', alpha=.6, lw=0)
    ax.plot(t, v, color='#2C2C2A', lw=1); top = max(v) + 1
    ct = [s['t'] for s in S if s['theta'] > 0.5]
    ax.vlines(ct, top, top + 1, color=col, lw=0.5)
    ax.set_ylim(0, top + 1.2); ax.set_xlim(t[0], t[-1]); ax.set_ylabel('speed (m/s)', fontsize=8)
    ax.set_title(f'{title}   LLM calls {len(ct) / len(S) * 100:.0f}%', fontsize=8, loc='left'); ax.spines[['top', 'right']].set_visible(False)
axes[-1].set_xlabel('time (s)', fontsize=8)
fig.legend(handles=[Patch(color='#B5D4F4', label='Turn / lane instruction'), Patch(color='#F0997B', label='Risk (TTC≤3 s)'),
                    Line2D([], [], color='#534AB7', lw=1, label='LLM call')], loc='upper right', fontsize=7, frameon=False, ncol=3)
fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig('figs/fig_call_timeline.pdf'); fig.savefig('figs/fig_call_timeline.png', dpi=200)

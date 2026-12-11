import json, glob, re, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NAV = re.compile(r'lane|\b(left|right)\b', re.I)
hz = lambda s: s.get("d_w", 99) < 8 or (s.get("d_b", 99) < 10 and s.get("ttc_b", 99) <= 2)
def steps(tag):
    out = []
    for d in sorted(glob.glob(f'runs/cl/{tag}_r[012]_p*_*')):
        for f in sorted(glob.glob(d + '/steps_*.jsonl')):
            out.append([s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s])
    return out
def situ(tag):
    c = {'normal': [0, 0], 'nav': [0, 0], 'hazard': [0, 0], 'all': [0, 0]}
    for S in steps(tag):
        for s in S:
            k = 'hazard' if hz(s) else 'nav' if NAV.search(str(s.get('inst') or '')) else 'normal'
            for kk in (k, 'all'): c[kk][0] += s['theta'] > .5; c[kk][1] += 1
    return {k: v[0] / max(v[1], 1) * 100 for k, v in c.items()}
W = 50
def curve(tag):
    acc, n, ev = np.zeros(2*W+1), np.zeros(2*W+1), 0
    for S in steps(tag):
        H = np.array([hz(s) for s in S]); C = np.array([s['theta'] > .5 for s in S], float); last = -10**9
        for i in [i for i in range(1, len(S)) if H[i] and not H[i-1]]:
            if i - last < 30: continue
            last = i; ev += 1
            for k in range(-W, W+1):
                j = i + k
                if 0 <= j < len(S): acc[k+W] += C[j]; n[k+W] += 1
    return acc / np.maximum(n, 1) * 100, ev
rows = [('Reproduced AdaDrive', 'L2ep1u2_short_learned', '#6B7280'), ('Ours (τ=0.459)', 'G3ndb_short', '#0F766E'), ('Ours, matched budget (τ=0.40)', 'G3ndb_t40_short', '#B45309')]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [1.1, 1]})
keys = ['normal', 'nav', 'hazard']; names = ['Normal', 'Nav instruction', 'Near-risk']; x = np.arange(3); w = 0.26
for i, (lab, tag, c) in enumerate(rows):
    v = situ(tag); vals = [v[k] for k in keys]
    a.bar(x + (i-1)*w, vals, w, color=c, label=f'{lab}  (overall {v["all"]:.0f}%)')
    for xi, y in zip(x + (i-1)*w, vals): a.text(xi, y + 0.6, f'{y:.0f}', ha='center', fontsize=8, color=c)
a.set_xticks(x); a.set_xticklabels(names); a.set_ylabel('LLM call rate (%)'); a.set_title('(a) Call rate by situation (16 routes × 3 runs)', fontsize=10, loc='left')
a.legend(fontsize=8, frameon=False); a.spines[['top', 'right']].set_visible(False)
t = np.arange(-W, W+1) / 10
for lab, tag, c in rows:
    y, ev = curve(tag); b.plot(t, y, color=c, lw=2, label=lab)
b.axvline(0, color='#D85A30', lw=1, ls='--'); b.axvspan(0, 5, color='#D85A30', alpha=0.06)
b.set_xlabel('time relative to near-risk onset (s)'); b.set_ylabel('LLM call rate (%)'); b.set_title(f'(b) Call rate around near-risk onset ({ev} events)', fontsize=10, loc='left')
b.legend(fontsize=8, frameon=False); b.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('figs/fig7_ours.png', dpi=200); fig.savefig('figs/fig7_ours.pdf'); print('saved figs/fig7_ours.png')

import json, glob, re, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NAV = re.compile(r'lane|\b(left|right)\b', re.I)
hz = lambda s: s.get("d_w", 99) < 8 or (s.get("d_b", 99) < 10 and s.get("ttc_b", 99) <= 2)
W = 50  # ±5 s at 10 Hz
def curve(tag):
    acc, n = np.zeros(2 * W + 1), np.zeros(2 * W + 1); ev = 0
    for d in sorted(glob.glob(f'runs/cl/{tag}_r[012]_p*_*')):
        for f in sorted(glob.glob(d + '/steps_*.jsonl')):
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if 'theta' in s]
            H = np.array([hz(s) for s in S]); C = np.array([s['theta'] > .5 for s in S], float)
            onsets = [i for i in range(1, len(S)) if H[i] and not H[i-1]]
            last = -10**9
            for i in onsets:
                if i - last < 30: continue          # 3 s 이내 재시작은 같은 사건
                last = i; ev += 1
                for k in range(-W, W + 1):
                    j = i + k
                    if 0 <= j < len(S): acc[k + W] += C[j]; n[k + W] += 1
    return acc / np.maximum(n, 1) * 100, ev
rows = [('Reproduced AdaDrive (22%)', 'L2ep1u2_short_learned', '#6B7280'), ('Ours, τ=0.459 (18%)', 'G3ndb_short', '#0F766E'), ('Ours, τ=0.40 (26%)', 'G3ndb_t40_short', '#B45309')]
fig, ax = plt.subplots(figsize=(7, 3.6)); t = np.arange(-W, W + 1) / 10
for lab, tag, c in rows:
    y, ev = curve(tag); ax.plot(t, y, color=c, lw=2, label=f'{lab}, {ev} events'); print(lab, ev, 'events', 'mean call -2..+2 s', y[W-20:W+21].mean().round(1))
ax.axvline(0, color='#D85A30', lw=1, ls='--'); ax.text(0.1, ax.get_ylim()[1]*0.95, 'near-risk onset', color='#D85A30', fontsize=9, va='top')
ax.set_xlabel('time relative to near-risk onset (s)'); ax.set_ylabel('LLM call rate (%)'); ax.legend(fontsize=9, frameon=False); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig('figs/fig7_agg.png', dpi=200); fig.savefig('figs/fig7_agg.pdf'); print('saved figs/fig7_agg.png')

import re, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
runs = [('G0', 'γ_r=0'), ('G3g05', 'γ_r=0.5'), ('G3', 'γ_r=1 (ours)'), ('G3g2', 'γ_r=2'), ('G3b15', 'B=0.15'), ('G3b35', 'B=0.35'), ('G3w1', 'w_B=1')]
cfg = {'G0': (0, .25, 10), 'G3g05': (.5, .25, 10), 'G3': (1, .25, 10), 'G3g2': (2, .25, 10), 'G3b15': (1, .15, 10), 'G3b35': (1, .35, 10), 'G3w1': (1, .25, 1)}
pat = re.compile(r'it(\d+)/\d+ L ([\d.]+) L_llm ([\d.]+) L_fuse ([\d.]+) L_ada ([\d.]+) call ([\d.]+) theta ([\d.]+).*?call_risk ([\d.]+) risk_frac ([\d.]+)')
def load(r):
    fs = sorted(glob.glob(f'logs/{r}_*.out'), key=lambda p: int(p.split('_')[-1][:-4]))
    rows = [list(map(float, m.groups())) for f in fs for l in open(f) for m in [pat.search(l)] if m]
    return np.array(rows) if rows else None
fig, ax = plt.subplots(2, 2, figsize=(11, 7)); ax = ax.ravel()
print(f"{'run':8s} {'γ_r':>4} {'B':>5} {'w_B':>4} | {'L_ada':>6} {'base≈L':>7} {'risk':>6} {'budget':>6} | {'call':>5} {'call_risk':>9}")
for r, lab in runs:
    A = load(r)
    if A is None: print(r, 'no log'); continue
    it, L, Ll, Lf, La, call, th, cr, rf = A.T
    sm = lambda y, k=20: np.convolve(y, np.ones(k) / k, 'valid')
    ax[0].plot(sm(it), sm(La), label=lab); ax[1].plot(sm(it), sm(call), label=lab); ax[2].plot(sm(it), sm(cr), label=lab); ax[3].plot(sm(it), sm(L - Ll), label=lab)
    g, B, w = cfg[r]; n = min(500, len(it)); tail = slice(-n, None)
    risk = g * np.mean(rf[tail] * (1 - cr[tail])); bud = w * (np.mean(call[tail]) - B) ** 2
    print(f"{r:8s} {g:4.1f} {B:5.2f} {w:4.0f} | {La[tail].mean():6.3f} {L[tail].mean():7.3f} {risk:6.3f} {bud:6.3f} | {call[tail].mean():5.3f} {cr[tail].mean():9.3f}")
for a, t in zip(ax, ['L_ada (total gate loss)', 'call rate (train, Gumbel)', 'call rate in risk frames', 'Δ = L_fast − L_LLM']): a.set_title(t, fontsize=10); a.set_xlabel('step'); a.spines[['top', 'right']].set_visible(False)
ax[0].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig('figs/loss_curves.png', dpi=160); print('saved figs/loss_curves.png')

import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
exec(open("event_tables.py").read().split("call = df")[0])   # 라벨 생성부 재사용 (ev dict)
call = df["call"].values > 0.5; theta = df["p_call"].values; ch = df["chunk"].values; nav = df["nav_id"].values
rng = np.random.default_rng(0)
print(f"{'사건':22s} {'건수':>5s} {'검출률':>7s} {'ev-AUROC':>9s}")
for name, lab in ev.items():
    L = lab.values; mid = L == "mid"
    # 사건 구간(연속 mid) 나누기
    evs = []; i = 0
    while i < len(L):
        if mid[i]:
            j = i
            while j + 1 < len(L) and mid[j + 1] and ch[j + 1] == ch[i]: j += 1
            evs.append((i, j)); i = j + 1
        else: i += 1
    if not evs: print(f"{name:22s}  (없음)"); continue
    det = np.mean([call[s:e + 1].any() for s, e in evs])
    pos = [theta[s:e + 1].max() for s, e in evs]
    neg = []
    for s, e in evs:
        n = e - s + 1
        cand = np.where((ch == ch[s]) & (nav == nav[s]) & (L == ""))[0]
        if len(cand) < n: continue
        for _ in range(3):   # 사건당 대조 창 3개
            k = rng.integers(0, len(cand) - n + 1); w = cand[k:k + n]
            neg.append(theta[w].max())
    auc = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg) if neg else float("nan")
    print(f"{name:22s} {len(evs):5d} {det*100:6.1f}% {auc:9.2f}")

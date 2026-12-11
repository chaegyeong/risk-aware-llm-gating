import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_parquet(sys.argv[1]).sort_values(["chunk", "frame"]).reset_index(drop=True)
FPS = 5
PRE, POST = 2 * FPS, 3 * FPS
TTC_THR, DECEL = 3.0, -2.0

def spans_from_mask(m):
    m = m.values; ch = df["chunk"].values
    out, start = [], None
    for i in range(len(m)):
        if m[i] and (start is None):
            start = i
        if start is not None and (not m[i] or ch[i] != ch[start]):
            out.append((start, i - 1)); start = None
    if start is not None: out.append((start, len(m) - 1))
    return out

def label_from_spans(spans, pre=PRE, post=POST):
    lab = np.full(len(df), "", dtype=object); ch = df["chunk"].values
    for s, e in spans:
        for i in range(max(0, s - pre), s):
            if ch[i] == ch[s] and lab[i] == "": lab[i] = "pre"
        lab[s:e + 1] = "mid"
        for i in range(e + 1, min(len(df), e + 1 + post)):
            if ch[i] == ch[e] and lab[i] == "": lab[i] = "post"
    return pd.Series(lab, index=df.index)

ev = {}
for name, ids in [("보행자 끼어들기", ["ped"]), ("자전거 출현", ["bike"]), ("신호 위반 차량", ["redveh_left", "redveh_ahead"])]:
    t = df["ev_t"]; sel = df["ev_id"].isin(ids)
    lab = pd.Series("", index=df.index, dtype=object)
    lab[sel & (t >= -PRE) & (t < 0)] = "pre"
    lab[sel & (t >= 0) & (t <= 1 * FPS)] = "mid"
    lab[sel & (t > 1 * FPS) & (t <= POST)] = "post"
    ev[name] = lab
if "ttc_vehicle" in df:
    ev["차량 접근 (TTC≤3s)"] = label_from_spans(spans_from_mask(df["ttc_vehicle"].fillna(99) <= TTC_THR))
if "ttc_walker" in df:
    ev["보행자 접근 (TTC≤3s)"] = label_from_spans(spans_from_mask(df["ttc_walker"].fillna(99) <= TTC_THR))
dv = df.groupby("chunk")["speed"].diff(FPS)
ev["급감속 (−2m/s/1s)"] = label_from_spans(spans_from_mask(dv.fillna(0) <= DECEL))
ev["교차로 (대조군)"] = label_from_spans(spans_from_mask(df["is_junction"].fillna(False).astype(bool)))

call = df["call"].values > 0.5
theta = df["p_call"].values
delta = df["delta"].values
print(f"{'사건':22s} {'n_mid':>7s} {'AUROC':>6s} | {'전':>6s} {'중':>6s} {'후':>6s} | {'Δ안':>7s} {'Δ밖':>7s}")
for name, lab in ev.items():
    mid = (lab == "mid").values
    if mid.sum() == 0:
        print(f"{name:22s}  (사건 없음)"); continue
    keys = df.loc[mid, ["chunk", "nav_id"]].drop_duplicates()
    same = df.set_index(["chunk", "nav_id"]).index.isin(pd.MultiIndex.from_frame(keys))
    ctrl = same & (lab == "").values
    y = np.where(mid, 1, np.where(ctrl, 0, -1)); use = y >= 0
    auc = roc_auc_score(y[use], theta[use])
    r = {k: call[(lab == k).values].mean() * 100 for k in ("pre", "mid", "post")}
    print(f"{name:22s} {mid.sum():7d} {auc:6.2f} | {r['pre']:5.1f}% {r['mid']:5.1f}% {r['post']:5.1f}% | "
          f"{delta[mid].mean():7.3f} {delta[ctrl].mean():7.3f}")
print(f"\n전체 호출률 {call.mean()*100:.1f}%  전체 Δ {delta.mean():.3f}")

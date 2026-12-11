"""adapter 선택기: probe fp(f' 평균) → in-path 위험. python probe_fit.py <RUN> → outputs/selector_<RUN>.npz"""
import numpy as np, pandas as pd, glob, os, sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
RUN = sys.argv[1] if len(sys.argv) > 1 else "C2_llmrisk"
TRAIN = sys.argv[2] if len(sys.argv) > 2 else None   # 학습 probe 폴더 (있으면 여기서 학습, val 에서 평가)
def load(run, label):
    L = pd.read_parquet(label); pos = L[L.inpath == 1].groupby("chunk").frame.apply(set).to_dict()
    X, y, g = [], [], []
    for f in sorted(glob.glob(f"runs/probe/{run}/*.npz")):
        c = os.path.basename(f)[:-4]; z = np.load(f); fr = z["frame"]
        X.append(z["fp"]); y.append(np.isin(fr, list(pos.get(c, ()))).astype(int)); g += [c] * len(fr)
    return np.concatenate(X), np.concatenate(y), np.array(g)
if TRAIN:
    Xt, yt, gt = load(TRAIN, "outputs/inpath_train.parquet"); Xv, yv, gv = load(RUN, "outputs/inpath_labels.parquet")
    print(f"train {TRAIN}: {len(yt):,} frames, in-path {yt.sum():,}   val {RUN}: {len(yv):,} frames, in-path {yv.sum():,}")
    sc = StandardScaler().fit(Xt); clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(sc.transform(Xt), yt)
    print(f"selector val AUROC (train->val, no leakage): {roc_auc_score(yv, clf.decision_function(sc.transform(Xv))):.3f}")
    w = clf.coef_[0] / sc.scale_; b = clf.intercept_[0] - (clf.coef_[0] * sc.mean_ / sc.scale_).sum()
    p = 1 / (1 + np.exp(-(Xv @ w + b)))
    for thr in (0.3, 0.5, 0.7): print(f"  thr {thr}: val recall {((p > thr) & (yv == 1)).sum() / max(yv.sum(),1)*100:.0f}%  선택률 {(p > thr).mean()*100:.1f}%")
    np.savez(f"outputs/selector_{RUN}_train.npz", w=w.astype(np.float32), b=np.float32(b)); print("saved", f"outputs/selector_{RUN}_train.npz"); sys.exit()
L = pd.read_parquet("outputs/inpath_labels.parquet")
pos = L[L.inpath == 1].groupby("chunk").frame.apply(set).to_dict()
X, y, g = [], [], []
for f in sorted(glob.glob(f"runs/probe/{RUN}/*.npz")):
    c = os.path.basename(f)[:-4]; z = np.load(f)
    fr = z["frame"]; X.append(z["fp"]); y.append(np.isin(fr, list(pos.get(c, ()))).astype(int)); g += [c] * len(fr)
X, y, g = np.concatenate(X), np.concatenate(y), np.array(g)
print(f"{RUN}: frames {len(y):,}  in-path {y.sum():,} ({y.mean()*100:.2f}%)  chunks {len(set(g))}")
sc = StandardScaler().fit(X); Xs = sc.transform(X)
aucs = []
for tr, te in GroupKFold(5).split(Xs, y, g):
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xs[tr], y[tr])
    aucs.append(roc_auc_score(y[te], clf.decision_function(Xs[te])))
print(f"selector frame AUROC (5-fold by chunk): {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xs, y)
w = clf.coef_[0] / sc.scale_; b = clf.intercept_[0] - (clf.coef_[0] * sc.mean_ / sc.scale_).sum()   # 원 공간으로 접기
p = 1 / (1 + np.exp(-(X @ w + b)))
for thr in (0.3, 0.5, 0.7):
    print(f"  thr {thr}: recall {((p > thr) & (y == 1)).sum() / max(y.sum(),1)*100:.0f}%  선택률 {(p > thr).mean()*100:.1f}%")
np.savez(f"outputs/selector_{RUN}.npz", w=w.astype(np.float32), b=np.float32(b)); print("saved", f"outputs/selector_{RUN}.npz")

#!/usr/bin/env python
"""vlmgate/train.py 패치: chunks.json 에 train_p / train_g 가 있으면 그걸로 planner/게이트 세트를 정함 (경로 단위 분할).
없으면 예전 방식(train 청크 무작위 75:25) 그대로. 한 번만 실행. 원본은 train.py.bak 로 보존.
Usage (repo 루트): python patch_train_split.py
"""
import shutil

p = "vlmgate/train.py"
s = open(p).read()
if "train_p" in s:
    print("이미 패치됨"); raise SystemExit
shutil.copy(p, p + ".bak")
old1 = '''        allc = [c for c in load_chunks(cfg) if c["split"] == "train"]
        rs = np.random.RandomState(args.split_seed); perm = rs.permutation(len(allc))
        n_p = int(round(args.planner_frac * len(allc)))
        pset, gset = [allc[i] for i in perm[:n_p]], [allc[i] for i in perm[n_p:]]'''
new1 = '''        allch = load_chunks(cfg)
        if any(c["split"] in ("train_p", "train_g") for c in allch):   # resplit.py: 경로 단위 분할
            pset = [c for c in allch if c["split"] == "train_p"]
            gset = [c for c in allch if c["split"] == "train_g"]
        else:
            allc = [c for c in allch if c["split"] == "train"]
            rs = np.random.RandomState(args.split_seed); perm = rs.permutation(len(allc))
            n_p = int(round(args.planner_frac * len(allc)))
            pset, gset = [allc[i] for i in perm[:n_p]], [allc[i] for i in perm[n_p:]]'''
old2 = 'ds = WindowDataset(cfg, splits=("train",), train=True, chunks=train_chunks)'
new2 = 'ds = WindowDataset(cfg, splits=("train", "train_p", "train_g"), train=True, chunks=train_chunks)'
assert old1 in s and old2 in s, "train.py 구조가 예상과 다름 — 패치 중단"
s = s.replace(old1, new1).replace(old2, new2)
open(p, "w").write(s)
print("패치 완료 (원본 vlmgate/train.py.bak)")

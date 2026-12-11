#!/usr/bin/env python
"""타운 기준 학습/테스트 재분할 + 학습 안에서 planner/게이트를 '경로' 단위로 분할.

  테스트 타운 (기본 1,2,4,7,10): split 그대로 둠 (heldout, heldout_plus, unseen_long ...) — 처음 보는 타운
  학습 타운 (기본 3,5,6):       split → train_p (planner 학습) / train_g (게이트 학습), 경로 단위로 75:25 (프레임 기준)
  경로 = 시작 위치(10 m 격자)가 같은 청크 묶음 → 같은 경로를 날씨만 바꾼 청크가 planner/게이트 양쪽에 들어가지 않음
  원래 split 은 split_orig 에 보존, chunks.json 은 백업 후 덮어씀.

Usage (repo 루트, 03_build_frame_table 이후):
  python resplit.py --dry-run
  python resplit.py
"""
import argparse
import json
import os
import re
import shutil
import time

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    ap.add_argument("--train-towns", default="3,5,6")
    ap.add_argument("--planner-frac", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    R = a.data_root
    path = os.path.join(R, "chunks.json")
    chunks = json.load(open(path))
    tt = {int(x) for x in a.train_towns.split(",")}

    rows = []
    for i, c in enumerate(chunks):
        n = os.path.basename(c["route"].strip("/"))
        town = int(re.search(r"town(\d+)", n).group(1))
        fp = os.path.join(R, "frames", n + ".parquet")
        frames = len(pd.read_parquet(fp, columns=["frame"])) if os.path.exists(fp) else 0
        rk = None
        mp = os.path.join(R, "raw", c["route"].strip("/"), "measurements", "0000.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            x, y = m.get("x", m.get("gps_x")), m.get("y", m.get("gps_y"))
            rk = f"t{town:02d}_{int(round(x / 10.0))}_{int(round(y / 10.0))}"
        rows.append(dict(i=i, name=n, town=town, split=c.get("split_orig", c["split"]), frames=frames, route=rk or n))
    d = pd.DataFrame(rows)
    missing = d[(d.frames == 0)]
    if len(missing):
        print(f"[warn] 프레임 표 없는 청크 {len(missing)}개 (다운로드/03 미완?) — 학습 분할에서 제외: {missing.name.tolist()[:5]} ...")

    tr = d[d.town.isin(tt) & (d.frames > 0)]
    rng = np.random.RandomState(a.seed)
    pset = set()
    for town, tq in tr.groupby("town"):              # 타운별로 75:25 (게이트 세트가 한 타운에 쏠리지 않게)
        groups = tq.groupby("route").frames.sum()
        order = groups.index.values[rng.permutation(len(groups))]
        target, acc = a.planner_frac * groups.sum(), 0
        for g in order:
            if acc >= target:
                break
            pset.add(g); acc += groups[g]
    d["new"] = d.split
    d.loc[tr.index, "new"] = np.where(tr.route.isin(pset), "train_p", "train_g")
    d.loc[d.town.isin(tt) & (d.frames == 0), "new"] = "excluded"

    print("재분할 결과 (프레임)")
    print(d.pivot_table(index="new", columns="town", values="frames", aggfunc="sum", fill_value=0))
    tot = d[d.new != "excluded"].frames.sum()
    trn = d[d.new.isin(["train_p", "train_g"])].frames.sum()
    print(f"학습 {trn:,} ({trn / tot:.0%}) : 테스트 {tot - trn:,} ({1 - trn / tot:.0%})")
    for s in ("train_p", "train_g"):
        q = d[d.new == s]
        print(f"  {s}: 청크 {len(q)}, 경로 {q.route.nunique()}, 프레임 {q.frames.sum():,}")
    ov = set(d[d.new == "train_p"].route) & set(d[d.new == "train_g"].route)
    print(f"  planner/게이트 경로 겹침: {len(ov)} (0 이어야 함)")
    if a.dry_run:
        print("[dry-run] chunks.json 변경 없음"); return
    bak = path + time.strftime(".bak_%Y%m%d_%H%M%S"); shutil.copy(path, bak)
    for r in d.itertuples():
        c = chunks[r.i]
        c.setdefault("split_orig", c["split"])
        c["split"] = r.new
    json.dump(chunks, open(path, "w"), indent=1)
    print(f"→ {path} (백업 {bak})")


if __name__ == "__main__":
    main()

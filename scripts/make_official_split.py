#!/usr/bin/env python
"""chunks.json 을 LMDrive 공식 분할(날씨 기준)로 다시 표시한다.
  공식: train = weather 0~11, 14~19 / val = weather 12, 13, 20  (LMDrive config notice_llava15_visual_encoder_r50_seq40.yaml)
  청크 이름의 _wNN_ 에서 날씨를 읽는다. 원래 split 은 split_town 으로 보존 (타운 분리 실험용), 백업 후 덮어씀.
python scripts/make_official_split.py --dry-run   →  python scripts/make_official_split.py
"""
import argparse, json, os, re, shutil, time, collections
ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
p = os.path.join(a.data_root, "chunks.json")
chunks = json.load(open(p))
VAL = {12, 13, 20}
cnt, bad = collections.Counter(), []
for c in chunks:
    n = os.path.basename(c["route"].rstrip("/"))
    m = re.search(r"_w(\d+)_", n)
    if not m:
        bad.append(n); continue
    w = int(m.group(1)); town = re.search(r"town(\d+)", n).group(1)
    new = "val" if w in VAL else "train"
    cnt[(new, town)] += 1
    if not a.dry_run:
        c.setdefault("split_town", c["split"])   # 타운 분리 실험의 split (train_p/train_g/heldout/...) 보존
        c["split"] = new
print("청크 수 (split, town):"); [print(" ", k, v) for k, v in sorted(cnt.items())]
if bad: print(f"[warn] 날씨를 못 읽은 청크 {len(bad)}개: {bad[:5]}")
if not a.dry_run:
    bak = p + time.strftime(".bak_official_%Y%m%d_%H%M%S"); shutil.copy(p, bak)
    json.dump(chunks, open(p, "w"), indent=1); print(f"→ {p} (백업 {bak})")

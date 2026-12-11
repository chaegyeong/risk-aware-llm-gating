#!/usr/bin/env python
"""단계 B: chunks_full.json 중 아직 캐시(features/*.npy)가 없는 청크를 묶음으로 나눈다.
→ $DATA_ROOT/batches/bNN.json  (VG_CHUNKS=batches/bNN.json 으로 02·03·04 에 넘김)

묶음은 섞어서(seed 0) 만든다 — 중간에 멈춰도 train/val·tiny/short/long 비율이 유지되게.
python scripts/make_batches.py --size 1000
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config, feat_path

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--src", default="chunks_full.json")
ap.add_argument("--size", type=int, default=1000)
a = ap.parse_args()
cfg = load_config(a.config)
root = cfg["paths"]["data_root"]
allc = json.load(open(os.path.join(root, a.src)))
todo = [c for c in allc if not os.path.exists(feat_path(cfg, c["route"]))]
random.Random(0).shuffle(todo)
os.makedirs(os.path.join(root, "batches"), exist_ok=True)
nb = (len(todo) + a.size - 1) // a.size
for i in range(nb):
    b = todo[i * a.size:(i + 1) * a.size]
    json.dump(b, open(os.path.join(root, "batches", f"b{i:02d}.json"), "w"), indent=1)
    fr = sum(c["frames"] for c in b)
    print(f"b{i:02d}: {len(b):5d} 청크 {fr:9,} 프레임  원본 ≈ {fr*0.29/1024:5.0f} GB")
print(f"캐시 있음 {len(allc)-len(todo):,} / 전체 {len(allc):,} → 묶음 {nb} 개")

#!/usr/bin/env python
"""frozen 인코더로 청크의 모든 프레임(10 Hz) 토큰을 캐시 → $DATA_ROOT/features/<chunk>.npy (N,106,256) fp16

  python scripts/04_cache_features.py                 # 캐시 없는 청크 전부 (순차)
  python scripts/04_cache_features.py --chunk-index 3 --chunk-stride 15  # SLURM array 태스크 3 이 청크 3,18,33,48 담당
  python scripts/04_cache_features.py --purge-raw     # 캐시 검증된 청크의 rgb/lidar 원본 삭제 (CPU, 로그인 노드)
"""
import argparse, os, sys, shutil, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config, load_chunks, raw_dir, frames_path, feat_path
from vlmgate import encoder as enc


class FrameDS(Dataset):
    def __init__(self, route_dir, df):
        self.rd, self.frames, self.speed = route_dir, df["frame"].values, df["speed"].values

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        f = int(self.frames[i])
        try:
            d = enc.load_frame(self.rd, f, self.speed[i])
        except FileNotFoundError:
            d = enc.load_frame(self.rd, max(f - 1, 0), self.speed[i])  # LMDrive 도 이전 프레임으로 대체
        d["frame"] = torch.tensor(f)
        return d


def cache_one(cfg, c, model, device, bs, workers):
    df = pd.read_parquet(frames_path(cfg, c["route"]))
    ds = FrameDS(raw_dir(cfg, c["route"]), df)
    dl = DataLoader(ds, batch_size=bs, num_workers=workers, pin_memory=True)
    out = np.zeros((len(ds), enc.N_TOKENS, enc.FEAT_DIM), dtype=np.float16)
    frames = np.zeros(len(ds), dtype=np.int32)
    k, t0 = 0, time.time()
    for b in dl:
        fr = b.pop("frame")
        f = enc.encode_batch(model, b, device)
        out[k:k + len(fr)] = f.cpu().numpy().astype(np.float16)
        frames[k:k + len(fr)] = fr.numpy()
        k += len(fr)
        if (k // bs) % 20 == 0:
            print(f"  {k}/{len(ds)} {(time.time()-t0)/max(k,1)*1000:.1f} ms/frame", flush=True)
    assert k == len(ds)
    fp = feat_path(cfg, c["route"])
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    np.save(fp + ".tmp.npy", out)
    np.save(fp.replace(".npy", ".idx.npy"), frames)
    os.replace(fp + ".tmp.npy", fp)
    print(f"[ok] {c['route']} {out.shape} {time.time()-t0:.0f}s → {fp}", flush=True)


def cache_ok(cfg, c):
    fp = feat_path(cfg, c["route"])
    if not (os.path.exists(fp) and os.path.exists(fp.replace(".npy", ".idx.npy"))):
        return False
    try:
        a = np.load(fp, mmap_mode="r")
        n = len(pd.read_parquet(frames_path(cfg, c["route"]), columns=["frame"]))
        return a.shape == (n, enc.N_TOKENS, enc.FEAT_DIM) and np.isfinite(np.asarray(a[-1], dtype=np.float32)).all()
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunk-index", type=int, default=None)
    ap.add_argument("--chunk-stride", type=int, default=1, help="array 태스크 수 (chunk_index 부터 stride 간격으로 담당)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--purge-raw", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    chunks = load_chunks(cfg)

    if args.purge_raw:
        freed = 0
        for c in chunks:
            rd = raw_dir(cfg, c["route"])
            if not os.path.isdir(rd) or not cache_ok(cfg, c):
                continue
            for d in ("rgb_full", "rgb_front", "rgb_left", "rgb_right", "rgb_rear", "lidar", "lidar_odd",
                      "birdview", "topdown", "3d_bbs", "affordances", "rgb_center"):
                p = os.path.join(rd, d)
                if os.path.isdir(p):
                    freed += sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))
                    shutil.rmtree(p)
            print("[purged]", c["route"])
        print(f"약 {freed/1e9:.1f} GB 확보 (measurements/actors_data 는 유지)")
        return

    todo = [c for c in chunks if os.path.isdir(raw_dir(cfg, c["route"])) and os.path.exists(frames_path(cfg, c["route"]))
            and not cache_ok(cfg, c)]
    if args.chunk_index is not None:
        mine = chunks[args.chunk_index::args.chunk_stride]   # 태스크 i 는 i, i+stride, i+2*stride ... 담당
        todo = [c for c in mine if os.path.isdir(raw_dir(cfg, c["route"])) and os.path.exists(frames_path(cfg, c["route"]))
                and not cache_ok(cfg, c)]
        print(f"task {args.chunk_index}: 담당 {len(mine)} 청크 중 캐시 필요 {len(todo)}")
    if not todo:
        print("캐시할 청크 없음"); return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = enc.load_encoder(cfg["paths"]["encoder_ckpt"], device)
    for c in todo:
        cache_one(cfg, c, model, device, args.batch_size, args.workers)


if __name__ == "__main__":
    main()

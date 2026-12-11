#!/usr/bin/env python
"""chunks.json 의 청크를 HF 에서 하나씩 받아 압축을 풀고 검증한 뒤 tar 를 지운다.

- 순차 다운로드 (동시 접속 1개). 재실행하면 이미 풀린 청크는 건너뜀.
- --max-chunks N : 이번 job 에서 N 개만 처리 (짧은 --time 으로 여러 번 던지기)
- --only-split train|val|heldout
"""
import argparse, os, sys, tarfile, shutil, time, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config, load_chunks, raw_dir

REQ_ANY_RGB = ("rgb_full", "rgb_front")
REQ = ("lidar", "lidar_odd", "measurements")


def verify(rd):
    if not os.path.isdir(rd):
        return False, "no dir"
    if not any(os.path.isdir(os.path.join(rd, x)) for x in REQ_ANY_RGB):
        return False, "no rgb"
    for x in REQ:
        if not os.path.isdir(os.path.join(rd, x)):
            return False, f"no {x}"
    n_m = len([f for f in os.listdir(os.path.join(rd, "measurements")) if f.endswith(".json")])
    if n_m < 50:
        return False, f"too few measurements ({n_m})"
    return True, f"{n_m} frames"


def extract(tar_path, dest_parent, route):
    """tar 안의 최상위 폴더명이 route 의 basename 이면 dest_parent 아래로, 아니면 raw_dir 로 직접."""
    base = os.path.basename(route.rstrip("/"))
    with tarfile.open(tar_path) as tf:
        names = tf.getnames()
        top = set(n.split("/")[0] for n in names if n and not n.startswith("."))
        if top == {base}:
            tf.extractall(dest_parent)
        else:
            tf.extractall(os.path.join(dest_parent, base))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-chunks", type=int, default=999)
    ap.add_argument("--only-split", default=None)
    ap.add_argument("--keep-tar", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    from huggingface_hub import hf_hub_download

    chunks = load_chunks(cfg)
    if args.only_split:
        chunks = [c for c in chunks if c["split"] == args.only_split]
    tar_root = os.path.join(cfg["paths"]["data_root"], "raw_tar")
    os.makedirs(tar_root, exist_ok=True)
    done = 0
    for c in chunks:
        if done >= args.max_chunks:
            break
        rd = raw_dir(cfg, c["route"])
        ok, msg = verify(rd)
        if ok:
            print(f"[skip] {c['route']} ({msg})")
            continue
        t0 = time.time()
        print(f"[get ] {c['hf_file']} ...", flush=True)
        tar_path = hf_hub_download("OpenDILabCommunity/LMDrive", c["hf_file"], repo_type="dataset",
                                   local_dir=tar_root)
        dest_parent = os.path.dirname(rd)
        os.makedirs(dest_parent, exist_ok=True)
        extract(tar_path, dest_parent, c["route"])
        ok, msg = verify(rd)
        print(f"[{'ok' if ok else 'BAD'}] {c['route']} {msg} {time.time()-t0:.0f}s", flush=True)
        if not ok:
            # 다음 재실행 때 다시 받도록 흔적 제거
            shutil.rmtree(rd, ignore_errors=True)
            continue
        if not args.keep_tar:
            os.remove(tar_path)
        done += 1
    print(f"이번 실행 {done} 청크 완료")


if __name__ == "__main__":
    main()

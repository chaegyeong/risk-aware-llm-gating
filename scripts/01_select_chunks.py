#!/usr/bin/env python
"""청크(루트 기록) 선정: A급 notice(보행자 50, 자전거 51) 밀도가 높은 long 청크 위주.

입력: $DATA_ROOT/index/{navigation_instruction_list.txt, notice_instruction_list.json}
출력: $DATA_ROOT/chunks.json  — [{route, town, weather, kind, frames, nA, nB, split, hf_file}]

split 규칙 (configs/default.yaml):
  - town ∈ towns_heldout            → 'heldout'  (조건1: 낯선 타운)
  - weather ∈ weathers_val          → 'val'
  - 그 외                            → 'train'
"""
import argparse, json, os, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlmgate.common import load_config

A_IDS = {50, 51}
B_IDS = {53, 54}


def kind_of(route):
    m = re.search(r"_(tiny|short|long)_", route)
    return m.group(1) if m else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-long", type=int, default=None)
    ap.add_argument("--n-short", type=int, default=None)
    ap.add_argument("--n-heldout", type=int, default=None)
    ap.add_argument("--list-hf", action="store_true", help="HF 저장소 파일 목록으로 hf_file 을 확정 (네트워크 필요)")
    ap.add_argument("--extra", type=int, default=0, help="기존 chunks.json 에 A급 밀도 상위 청크 N 개 추가 (split=extra / heldout)")
    ap.add_argument("--kinds", default="short,tiny")
    args = ap.parse_args()
    cfg = load_config(args.config)
    n_long = args.n_long or cfg["data"]["n_long"]
    n_short = args.n_short or cfg["data"]["n_short"]
    n_heldout = args.n_heldout or cfg["data"].get("n_heldout", 8)
    data_root = cfg["paths"]["data_root"]
    idx = os.path.join(data_root, "index")

    routes = {}
    with open(os.path.join(idx, "navigation_instruction_list.txt")) as f:
        for line in f:
            if len(line) < 10:
                continue
            info = json.loads(line)
            r = info["route_path"].strip("/")
            if r not in routes:
                routes[r] = dict(route=r, town=int(info["town_id"]), weather=int(info["weather_id"]),
                                 frames=int(info["route_frames"]), kind=kind_of(r), nA=0, nB=0, n_nav=0)
            routes[r]["n_nav"] += 1

    notice = json.load(open(os.path.join(idx, "notice_instruction_list.json")))
    for r, lst in notice.items():
        r = r.strip("/")
        if r not in routes:
            continue
        for n in lst:
            iid = int(n["instruction_id"])
            if iid in A_IDS:
                routes[r]["nA"] += 1
            elif iid in B_IDS:
                routes[r]["nB"] += 1

    for r in routes.values():
        r["densA"] = r["nA"] / max(r["frames"], 1) * 1000  # A급 / 1000 프레임
        if r["town"] in cfg["data"]["towns_heldout"]:
            r["split"] = "heldout"
        elif r["weather"] in cfg["data"]["weathers_val"]:
            r["split"] = "val"
        else:
            r["split"] = "train"

    if args.extra:
        prev = json.load(open(os.path.join(data_root, "chunks.json")))
        have = {c["route"] for c in prev}
        kinds = set(args.kinds.split(","))
        cand = sorted([r for r in routes.values() if r["route"] not in have and r["kind"] in kinds and r["nA"] >= 5],
                      key=lambda r: -r["densA"])[:args.extra]
        for r in cand:
            r["split"] = "heldout" if r["town"] in cfg["data"]["towns_heldout"] else "extra"   # extra = 학습 타운이지만 플래너/게이트가 못 본 청크 (사건 평가용)
            r["hf_file"] = r["route"] + ".tar.gz"
        if args.list_hf:
            from huggingface_hub import HfApi
            files = set(HfApi().list_repo_files("OpenDILabCommunity/LMDrive", repo_type="dataset"))
            by_base = {os.path.basename(f): f for f in files if f.endswith(".tar.gz")}
            for r in cand: r["hf_file"] = by_base.get(os.path.basename(r["route"]) + ".tar.gz", r["hf_file"])
            cand = [r for r in cand if r["hf_file"] in files]
        print(f"추가 {len(cand)} 청크: {sum(r['frames'] for r in cand):,} 프레임, A급 {sum(r['nA'] for r in cand):,} "
              f"(heldout {sum(r['split']=='heldout' for r in cand)}, extra {sum(r['split']=='extra' for r in cand)})")
        json.dump(prev + cand, open(os.path.join(data_root, "chunks.json"), "w"), indent=1)
        print("→ chunks.json 총", len(prev) + len(cand)); return

    longs = sorted([r for r in routes.values() if r["kind"] == "long" and r["split"] != "heldout"],
                   key=lambda r: -r["densA"])
    shorts = sorted([r for r in routes.values() if r["kind"] == "short" and r["split"] != "heldout"],
                    key=lambda r: -r["densA"])
    heldout = sorted([r for r in routes.values() if r["split"] == "heldout" and r["kind"] in ("long", "short")],
                     key=lambda r: -r["densA"])[:n_heldout]

    # val 날씨 청크가 최소 25 % 는 들어가게
    sel_long, n_val = [], 0
    for r in longs:
        if len(sel_long) >= n_long:
            break
        sel_long.append(r)
        n_val += r["split"] == "val"
    need_val = max(0, int(0.25 * n_long) - n_val)
    for r in longs:
        if need_val <= 0:
            break
        if r["split"] == "val" and r not in sel_long:
            sel_long[-1] = r  # 밀도 최하위 train 청크를 val 로 교체
            need_val -= 1
    sel = sel_long + shorts[:n_short] + heldout
    for r in sel:
        r["hf_file"] = r["route"] + ".tar.gz"

    if args.list_hf:
        from huggingface_hub import HfApi
        files = set(HfApi().list_repo_files("OpenDILabCommunity/LMDrive", repo_type="dataset"))
        by_base = {os.path.basename(f): f for f in files if f.endswith(".tar.gz")}
        miss = 0
        for r in sel:
            base = os.path.basename(r["route"]) + ".tar.gz"
            if r["hf_file"] not in files:
                if base in by_base:
                    r["hf_file"] = by_base[base]
                else:
                    r["hf_file"] = None; miss += 1
        print(f"HF 매칭 실패 {miss}/{len(sel)}")
        sel = [r for r in sel if r["hf_file"]]

    tot_frames = sum(r["frames"] for r in sel)
    print(f"선정 {len(sel)} 청크, {tot_frames:,} 프레임 (≈ {tot_frames/10/60:.0f} 분), "
          f"A급 {sum(r['nA'] for r in sel):,}, B급 {sum(r['nB'] for r in sel):,}")
    for s in ("train", "val", "heldout"):
        rs = [r for r in sel if r["split"] == s]
        print(f"  {s:8s} {len(rs):3d} 청크 {sum(r['frames'] for r in rs):9,} 프레임 A급 {sum(r['nA'] for r in rs):,}")
    # 대략 용량: 프레임당 ~1 MB (rgb_full jpg + lidar 2개 + json)
    print(f"예상 다운로드 용량 ≈ {tot_frames * 1.0 / 1024:.0f} GB (프레임당 1 MB 가정)")
    out = os.path.join(data_root, "chunks.json")
    json.dump(sel, open(out, "w"), indent=1)
    print("→", out)


if __name__ == "__main__":
    main()

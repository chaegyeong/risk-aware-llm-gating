#!/usr/bin/env python
"""단계 B: LMDrive 데이터셋 전체 청크 목록 (논문처럼 전체 학습) + 공식 날씨 분할.

01_select_chunks.py 의 index 읽기·kind_of·A/B 사건 집계를 그대로 재사용하고, 밀도 기준 선별 없이 전부 넣는다.
  split       = 공식 (val = weather 12·13·20, 나머지 train)    ← 메인 실험
  split_town  = 타운 분리 (towns_heldout → heldout, 나머지 train) ← 일반화 추가 실험
출력은 chunks_full.json (기존 chunks.json 은 단계 A 학습·평가가 쓰는 중이라 건드리지 않음).

python scripts/select_all_official.py --list-hf            # 목록 + HF 매칭 + 용량 추정 (네트워크)
python scripts/select_all_official.py --kinds tiny,short   # 종류 제한
"""
import argparse, collections, importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sel01", os.path.join(HERE, "01_select_chunks.py"))
sel01 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sel01)
VAL_WEATHER = {12, 13, 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--kinds", default="", help="쉼표 구분 (예: tiny,short,long). 비우면 전부")
    ap.add_argument("--list-hf", action="store_true")
    ap.add_argument("--out", default="chunks_full.json")
    a = ap.parse_args()
    cfg = sel01.load_config(a.config)
    data_root = cfg["paths"]["data_root"]
    idx = os.path.join(data_root, "index")
    held = set(cfg["data"]["towns_heldout"])

    routes = {}
    with open(os.path.join(idx, "navigation_instruction_list.txt")) as f:
        for line in f:
            if len(line) < 10:
                continue
            info = json.loads(line)
            r = info["route_path"].strip("/")
            if r not in routes:
                routes[r] = dict(route=r, town=int(info["town_id"]), weather=int(info["weather_id"]),
                                 frames=int(info["route_frames"]), kind=sel01.kind_of(r), nA=0, nB=0, n_nav=0)
            routes[r]["n_nav"] += 1
    notice = json.load(open(os.path.join(idx, "notice_instruction_list.json")))
    for r, lst in notice.items():
        r = r.strip("/")
        if r in routes:
            for n in lst:
                iid = int(n["instruction_id"])
                routes[r]["nA"] += iid in sel01.A_IDS
                routes[r]["nB"] += iid in sel01.B_IDS

    kinds = set(k for k in a.kinds.split(",") if k)
    sel = [r for r in routes.values() if not kinds or r["kind"] in kinds]
    for r in sel:
        r["split"] = "val" if r["weather"] in VAL_WEATHER else "train"
        r["split_town"] = "heldout" if r["town"] in held else "train"
        r["hf_file"] = r["route"] + ".tar.gz"

    if a.list_hf:
        from huggingface_hub import HfApi
        files = set(HfApi().list_repo_files("OpenDILabCommunity/LMDrive", repo_type="dataset"))
        by_base = {os.path.basename(f): f for f in files if f.endswith(".tar.gz")}
        miss = 0
        for r in sel:
            if r["hf_file"] not in files:
                r["hf_file"] = by_base.get(os.path.basename(r["route"]) + ".tar.gz")
                miss += r["hf_file"] is None
        print(f"HF 매칭 실패 {miss}/{len(sel)}")
        sel = [r for r in sel if r["hf_file"]]

    # 기존(단계 A) 청크 표시 — 이미 캐싱된 것은 다시 받을 필요 없음
    old = os.path.join(data_root, "chunks.json")
    have = {c["route"].strip("/") for c in json.load(open(old))} if os.path.exists(old) else set()
    for r in sel:
        r["cached_phaseA"] = r["route"] in have

    tot = sum(r["frames"] for r in sel)
    new = [r for r in sel if not r["cached_phaseA"]]
    print(f"전체 {len(sel):,} 청크, {tot:,} 프레임 (10 Hz) | 단계 A 에서 이미 있음 {len(sel)-len(new):,} 청크")
    c = collections.Counter((r["split"], r["kind"]) for r in sel)
    for k in sorted(c):
        print(f"  {k[0]:5s} {k[1]:6s} {c[k]:6,} 청크  {sum(r['frames'] for r in sel if (r['split'], r['kind']) == k):11,} 프레임")
    print(f"  타운 분리 heldout(town {sorted(held)}): {sum(r['split_town']=='heldout' for r in sel):,} 청크")
    nf = sum(r["frames"] for r in new)
    print(f"새로 받을 원본 ≈ {nf/1024:,.0f} GB (프레임당 1 MB 가정), 캐시(5 Hz, 106×256 fp16) ≈ {nf/2*106*256*2/1e9:,.0f} GB")
    out = os.path.join(data_root, a.out)
    json.dump(sel, open(out, "w"), indent=1)
    print(f"→ {out}")


if __name__ == "__main__":
    main()

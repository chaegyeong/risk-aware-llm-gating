#!/usr/bin/env python
"""사건 표본 확대용 청크 선정 — chunks.json 에 새 split 으로 '추가'만 한다 (기존 항목 불변).

  heldout_plus : towns_heldout(7, 10) 의 아직 안 받은 long/short 청크, A급 밀도 순
  extra_long   : 학습에 쓴 타운(기본 3, 5)의 아직 안 받은 long 청크 중
                 비가 오지 않는 날씨(기본 0,1,2,3,4,5,8,9), A급 밀도 순
                 → val(전부 비)과 대비해 '비 vs 사건' 효과를 분리하기 위함

기존 split(train/val/heldout/extra)과 섞지 않으므로 학습 데이터에는 영향이 없다.
A급 밀도로 고르므로 사건 비율이 모집단보다 높다 → 결과는 split 별로만 보고할 것.

Usage (repo 루트에서, env.sh 로 DATA_ROOT 설정된 상태)
  python select_more.py --dry-run                       # 후보·용량만 출력
  python select_more.py --n-heldout 40 --n-extra 20     # chunks.json 백업 후 추가
  python select_more.py ... --list-hf                   # HF 파일 존재 확인(네트워크)
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.getcwd())
from vlmgate.common import load_config  # noqa: E402

A_IDS = {50, 51}
B_IDS = {53, 54}
MB_PER_FRAME = 0.30   # 실측: long 청크 8,398 프레임 = tar.gz 2.5 GB


def kind_of(route):
    m = re.search(r"_(tiny|short|long)_", route)
    return m.group(1) if m else "unknown"


def load_routes(idx):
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
        r["densA"] = r["nA"] / max(r["frames"], 1) * 1000
    return routes


def hf_path(r):
    # 기존 chunks.json 예: data/Town03/routes_town03_long_...tar.gz
    base = os.path.basename(r["route"])
    town_dir = "Town10HD" if r["town"] == 10 else f"Town{r['town']:02d}"
    return f"data/{town_dir}/{base}.tar.gz"


def summarize(name, rs):
    fr = sum(r["frames"] for r in rs)
    print(f"  {name:13s} {len(rs):3d} 청크 | 프레임 {fr:8,} | A급 {sum(r['nA'] for r in rs):6,} "
          f"| B급 {sum(r['nB'] for r in rs):6,} | 예상 tar ≈ {fr * MB_PER_FRAME / 1024:6.1f} GB")
    by = {}
    for r in rs:
        by.setdefault((r["town"], r["kind"]), [0, 0])
        by[(r["town"], r["kind"])][0] += 1
        by[(r["town"], r["kind"])][1] += r["frames"]
    for (t, k), (n, f) in sorted(by.items()):
        print(f"      Town{t:02d} {k:5s}: {n:3d} 청크, {f:,} 프레임")
    ws = sorted({r["weather"] for r in rs})
    print(f"      weather: {ws}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-heldout", type=int, default=40, help="heldout_plus 최대 청크 수 (0 이면 가능한 전부, 음수면 추가 안 함)")
    ap.add_argument("--extra-split", default="extra_long", help="학습 타운 추가분의 split 이름")
    ap.add_argument("--heldout-kinds", default="long,short")
    ap.add_argument("--n-extra", type=int, default=20, help="extra_long 청크 수 (0 이면 추가 안 함)")
    ap.add_argument("--extra-towns", default="3,5", help="학습·val 과 같은 타운으로 맞춤")
    ap.add_argument("--extra-weathers", default="0,1,2,3,4,5,8,9",
                    help="비가 확실히 없는 날씨 id (14~19 야간은 강수 정의 미확인이라 기본 제외)")
    ap.add_argument("--per-town", action="store_true", help="--n-extra 를 타운별 개수로 해석")
    ap.add_argument("--min-nA", type=int, default=1)
    ap.add_argument("--max-gb", type=float, default=400.0, help="split 별 예상 tar 용량 상한")
    ap.add_argument("--list-hf", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    data_root = cfg["paths"]["data_root"]
    path = os.path.join(data_root, "chunks.json")
    prev = json.load(open(path))
    have = {os.path.basename(c["route"].strip("/")) for c in prev}
    routes = load_routes(os.path.join(data_root, "index"))
    held_towns = set(cfg["data"]["towns_heldout"])
    val_w = set(cfg["data"]["weathers_val"])

    def fresh(r):
        return os.path.basename(r["route"]) not in have and r["nA"] >= a.min_nA

    def cap(rs, n):
        out, gb = [], 0.0
        for r in rs:
            if n and len(out) >= n:
                break
            g = r["frames"] * MB_PER_FRAME / 1024
            if gb + g > a.max_gb:
                continue
            out.append(r); gb += g
        return out

    hk = set(a.heldout_kinds.split(","))
    held = sorted([r for r in routes.values() if fresh(r) and r["town"] in held_towns and r["kind"] in hk],
                  key=lambda r: -r["densA"])
    held_all = held
    held = cap(held, a.n_heldout) if a.n_heldout >= 0 else []

    et = {int(x) for x in a.extra_towns.split(",")}
    ew = {int(x) for x in a.extra_weathers.split(",")} - val_w
    ext = sorted([r for r in routes.values() if fresh(r) and r["town"] in et and r["kind"] == "long"
                  and r["weather"] in ew], key=lambda r: -r["densA"])
    if a.n_extra <= 0:                                   # 0 이면 extra 추가 안 함
        ext = []
    elif a.per_town:                                     # 타운별로 n_extra 개씩 (한 타운 쏠림 방지)
        ext = sum([cap([r for r in ext if r["town"] == t], a.n_extra) for t in sorted(et)], [])
    else:
        ext = cap(ext, a.n_extra)

    for r in held:
        r["split"] = "heldout_plus"
    for r in ext:
        r["split"] = a.extra_split
    sel = held + ext
    for r in sel:
        r["hf_file"] = hf_path(r)

    if a.list_hf:
        from huggingface_hub import HfApi
        files = set(HfApi().list_repo_files("OpenDILabCommunity/LMDrive", repo_type="dataset"))
        by_base = {os.path.basename(f): f for f in files if f.endswith(".tar.gz")}
        miss = []
        for r in sel:
            if r["hf_file"] not in files:
                b = os.path.basename(r["hf_file"])
                if b in by_base:
                    r["hf_file"] = by_base[b]
                else:
                    miss.append(r["route"])
        print(f"HF 매칭 실패 {len(miss)}/{len(sel)}")
        sel = [r for r in sel if r["route"] not in miss]
        held = [r for r in sel if r["split"] == "heldout_plus"]
        ext = [r for r in sel if r["split"] == a.extra_split]

    print(f"heldout 타운 미수집 후보 전체: {len(held_all)} 청크, "
          f"{sum(r['frames'] for r in held_all):,} 프레임, A급 {sum(r['nA'] for r in held_all):,}")
    print("선정 결과")
    summarize("heldout_plus", held)
    summarize(a.extra_split, ext)
    tot = sum(r["frames"] for r in sel)
    print(f"  합계 {len(sel)} 청크, {tot:,} 프레임, 예상 tar ≈ {tot * MB_PER_FRAME / 1024:.1f} GB "
          f"(캐싱 후 --purge-raw 로 원본 삭제 권장)")
    print("  참고: 현재 사건 수율(첫 등장 ≤15 m) — val long 약 3/청크, heldout short 약 0.6/청크")

    if a.dry_run:
        print("[dry-run] chunks.json 변경 없음")
        return
    bak = path + time.strftime(".bak_%Y%m%d_%H%M%S")
    shutil.copy(path, bak)
    json.dump(prev + sel, open(path, "w"), indent=1)
    print(f"→ {path} 총 {len(prev) + len(sel)} (백업: {bak})")


if __name__ == "__main__":
    main()

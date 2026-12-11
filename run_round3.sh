#!/bin/bash
# 3라운드: 처음 보는 타운(Town01·02·04·06) long 맑은 날 청크(unseen_long) 추가 → seed0·seed1 게이트 평가
# 사전 조건: select_more.py --extra-split unseen_long --extra-towns 1,2,4,6 --per-town ... 로 chunks.json 에 추가
# 사용: bash run_round3.sh   (repo 루트)
# 공용 서버 규칙: GPU 는 캐싱·평가 단계에만 1장씩, 모든 job 에 --time, 동시 job 2개 이하
set -euo pipefail
REPO=/data/leecg1219/vlmgate/vlmgate_repro
cd $REPO; mkdir -p logs
CK0=runs/G_llm/last.pt
CK1=runs/G_llm_s1/last.pt
for c in $CK0 $CK1; do [ -f "$c" ] || { echo "체크포인트 없음: $c"; exit 1; }; done
grep -q '"unseen_long"' data/chunks.json 2>/dev/null || grep -q '"unseen_long"' "${DATA_ROOT:-data}/chunks.json" \
  || { echo "chunks.json 에 unseen_long 없음 — select_more.py 먼저"; exit 1; }
PRE='source /data/leecg1219/vlmgate/env.sh; conda activate lmdrive; cd '"$REPO"'; source env.sh'

# 1) 다운로드 + 프레임 표 (CPU)
J1=$(sbatch --parsable -p batch_ugrad -J vg_dl3 --cpus-per-task=8 --mem=32G --time=1-00:00:00 \
  -o logs/vg_dl3_%j.out --wrap "bash -c '$PRE; set -e
    python scripts/02_download.py --only-split unseen_long
    python scripts/03_build_frame_table.py'")
echo "download: $J1"

# 2) 특징 캐싱 (GPU 1) — 원본 유지 (사건 재유도·검수 스트립용)
J2=$(sbatch --parsable -p batch_ugrad -J vg_cache3 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=1-00:00:00 \
  --dependency=afterok:$J1 -o logs/vg_cache3_%j.out --wrap "bash -c '$PRE; set -e
    python scripts/04_cache_features.py'")
echo "cache: $J2"

# 3) 평가: seed0 / seed1 게이트 → unseen_long (각 GPU 1, 동시 2개)
J3=$(RUN=G_llm_unseen CKPT=$CK0 SPLITS=unseen_long \
  sbatch --parsable --time=12:00:00 --dependency=afterok:$J2 scripts/slurm/eval_frames.sbatch)
echo "eval seed0: $J3"
J4=$(RUN=G_llm_s1_unseen CKPT=$CK1 SPLITS=unseen_long \
  sbatch --parsable --time=12:00:00 --dependency=afterok:$J2 scripts/slurm/eval_frames.sbatch)
echo "eval seed1: $J4"
echo "확인: squeue -u \$USER"

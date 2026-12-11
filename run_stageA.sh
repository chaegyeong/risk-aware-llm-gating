#!/bin/bash
# 재분할·확장 학습 — 1단계 (다운로드 job 109110 뒤에 이어짐)
#   캐싱: GPU 1장 × 4개 병렬 (array)  →  planner seed 0·1·2 동시 (각 GPU 4장, 배치 16 = 글로벌 64, 세 planner 같은 설정)
# 2단계(게이트 seed·평가·closed-loop)는 planner 가 끝난 뒤 run_stageB.sh 로 (제출 job 16개 한도 때문)
# 사용: DL=109110 bash run_stageA.sh   (repo 루트)
set -euo pipefail
REPO=/data/leecg1219/vlmgate/vlmgate_repro
cd $REPO; mkdir -p logs
DL=${DL:?다운로드 job 번호를 DL= 로 주세요}
grep -q train_p vlmgate/train.py || { echo "train.py 패치 안 됨"; exit 1; }
PRE='source /data/leecg1219/vlmgate/env.sh; conda activate lmdrive; cd '"$REPO"'; source env.sh'

C=$(sbatch --parsable -p batch_ugrad -J vg_cache_par --array=0-3 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=12:00:00 \
  --dependency=afterok:$DL -o logs/vg_cache_par_%A_%a.out --wrap "bash -c '$PRE; set -e
    python scripts/04_cache_features.py --chunk-index \$SLURM_ARRAY_TASK_ID --chunk-stride 4'")
echo "cache x4: $C"

for s in 0 1 2; do
  P=$(RUN=P_big_s$s EXTRA_ARGS="--config configs/bs16.yaml --stage planner --lora-r 64 --lr-llm 2e-4 --epochs 8 --gate-warmup-epochs 99 --seed $s" \
    sbatch --parsable --gres=gpu:4 --cpus-per-task=24 --mem=128G --time=1-00:00:00 --dependency=afterok:$C scripts/slurm/train_gate.sbatch)
  echo "planner seed $s: $P"
done
squeue -u $USER

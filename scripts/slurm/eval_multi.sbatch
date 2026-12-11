#!/bin/bash
#SBATCH --job-name=vg_evalm
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# 여러 게이트 체크포인트를 순서대로 평가 → runs/<RUN>_all/frames_val.parquet
# 사용: RUNS="G_llm_s2 G_llm_s4" SPLITS=val,heldout,... sbatch scripts/slurm/eval_multi.sbatch
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
set -e
for R in $RUNS; do
  echo "=== $R ($(date))"
  python3 -m vlmgate.eval_frames --run ${R}_all --ckpt runs/$R/last.pt --splits $SPLITS
done

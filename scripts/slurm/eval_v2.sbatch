#!/bin/bash
#SBATCH --job-name=vg_ev2
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
# 사용: RUN=A1_base SPLITS=heldout sbatch --array=0-3 scripts/slurm/eval_v2.sbatch   (array 개수 = 청크 분할 수)
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
N=${SLURM_ARRAY_TASK_COUNT:-1}; I=${SLURM_ARRAY_TASK_ID:-0}
python3 -m vlmgate.eval_v2 --ckpt runs/$RUN/${CK:-last.pt} --splits ${SPLITS:-val} --out runs/${RUN}_eval_${TAG:-${SPLITS:-val}} ${RISK_TEXT:+--risk-text} \
  --chunk-index $I --chunk-stride $N

#!/bin/bash
#SBATCH --job-name=vg_cache
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.out
# GPU 1장 job × 15 태스크 (QOS 제출 한도 16 job 안). 태스크 i 가 청크 i, i+15, i+30 ... 을 순서대로 캐시.
# 다른 job 이 2개 이상 떠 있으면 --array=0-13 처럼 줄여서 제출.
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
mkdir -p logs
python scripts/04_cache_features.py --chunk-index $SLURM_ARRAY_TASK_ID --chunk-stride $((SLURM_ARRAY_TASK_MAX + 1)) --workers 8

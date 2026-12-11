#!/bin/bash
#SBATCH --partition=batch_ugrad
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -o pipefail
source /data/leecg1219/vlmgate/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
: "${B:?}"
echo "[$(date)] cache $B start (2 GPU)"
CUDA_VISIBLE_DEVICES=0 VG_CHUNKS=batches/$B.json python3 scripts/04_cache_features.py --chunk-index 0 --chunk-stride 2 > logs/cache_${B}_g0_$SLURM_JOB_ID.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 VG_CHUNKS=batches/$B.json python3 scripts/04_cache_features.py --chunk-index 1 --chunk-stride 2 > logs/cache_${B}_g1_$SLURM_JOB_ID.log 2>&1 &
wait
echo "[$(date)] cache $B done"

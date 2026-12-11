#!/bin/bash
#SBATCH --partition=batch_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
source /data/leecg1219/vlmgate/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
: "${B:?}"
echo "[$(date)] purge $B (missing cache → cache, then delete raw)"
VG_CHUNKS=batches/$B.json python3 scripts/04_cache_features.py --purge-raw
echo "[$(date)] purge $B done"; df -h data | tail -n 1

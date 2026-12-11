#!/bin/bash
#SBATCH --job-name=vgB_cache
#SBATCH --partition=batch_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# 단계 B 묶음 $B 특징 캐싱 (GPU 1). 원본 삭제는 다음 다운로드 job 이 CPU 로 한다 (GPU 유휴 방지).
set -eo pipefail
source /data/leecg1219/vlmgate/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
: "${B:?B=bNN}"
echo "[$(date)] cache $B"
VG_CHUNKS=batches/$B.json python3 scripts/04_cache_features.py
echo "[$(date)] cache $B done"

#!/bin/bash
#SBATCH --partition=batch_ugrad
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
source /data/leecg1219/vlmgate/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
: "${B:?}"
echo "[$(date)] download $B start"
VG_CHUNKS=batches/$B.json python3 scripts/02_download.py || echo "[warn] 02 exit $?"
echo "[$(date)] frame table $B"
VG_CHUNKS=batches/$B.json python3 scripts/03_build_frame_table.py || echo "[warn] 03 exit $?"
echo "[$(date)] download $B done"; df -h data | tail -n 1

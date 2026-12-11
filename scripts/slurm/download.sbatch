#!/bin/bash
#SBATCH --job-name=vg_dl
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# CPU 전용: GPU 를 요청하지 않는다. 한 job 이 청크 8개까지만 받고 끝난다 → 필요하면 다시 제출.
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
mkdir -p logs
python scripts/02_download.py --max-chunks ${MAX_CHUNKS:-8} ${ONLY_SPLIT:+--only-split $ONLY_SPLIT}
python scripts/03_build_frame_table.py

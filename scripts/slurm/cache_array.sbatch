#!/bin/bash
#SBATCH --job-name=vg_cache_arr
#SBATCH --partition=batch_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
source /data/leecg1219/vlmgate/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
python3 scripts/04_cache_features.py --chunk-index $SLURM_ARRAY_TASK_ID --chunk-stride 4

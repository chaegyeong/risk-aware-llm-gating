#!/bin/bash
#SBATCH --job-name=vg_smoke
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
mkdir -p logs
NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
torchrun --standalone --nproc_per_node=$NGPU -m vlmgate.train \
  --config configs/default.yaml --run-name smoke --epochs 1 --max-steps 200

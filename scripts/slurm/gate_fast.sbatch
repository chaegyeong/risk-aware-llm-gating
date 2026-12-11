#!/bin/bash
#SBATCH --job-name=vg_gate_fast
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%j.out
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
set -e
torchrun --standalone --nproc_per_node=2 -m vlmgate.train --config configs/bs16.yaml \
  --run-name G_big_s0_g0 --stage gate --init-ckpt runs/P_big_s0/last.pt \
  --lora-r 64 --auto-d-quantile 0.75 --auto-d-every-epoch --epochs 3 --seed 0
cat runs/G_big_s0_g0/state.json

#!/bin/bash
#SBATCH --job-name=vg_gate_big
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# 사용: P=P_big_s0 S=0 sbatch scripts/slurm/train_gate_big.sbatch
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
set -e
R=G_${P#P_}_g$S            # 예: G_big_s0_g0
echo "=== $R planner=$P seed=$S ($(date))"
torchrun --standalone --nproc_per_node=2 -m vlmgate.train --config configs/default.yaml \
  --run-name $R --stage gate --init-ckpt runs/$P/last.pt \
  --lora-r 64 --auto-d-quantile 0.75 --auto-d-every-epoch --epochs 3 --seed $S
cat runs/$R/state.json; echo

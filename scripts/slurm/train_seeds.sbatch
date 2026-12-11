#!/bin/bash
#SBATCH --job-name=vg_seeds
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# 게이트 seed 반복 (G_llm_s1 과 같은 설정, seed 만 변경). planner(runs/P_llm) 공유 → 게이트 학습 무작위성만 바뀜.
# 사용: SEEDS="2 3 4" sbatch scripts/slurm/train_seeds.sbatch
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
set -e
for s in ${SEEDS:-2 3 4}; do
  echo "=== seed $s ($(date))"
  torchrun --standalone --nproc_per_node=2 -m vlmgate.train --config configs/default.yaml \
    --run-name G_llm_s$s --stage gate --init-ckpt runs/P_llm/last.pt \
    --lora-r 64 --auto-d-quantile 0.75 --auto-d-every-epoch --epochs 3 --seed $s
  cat runs/G_llm_s$s/state.json; echo
done

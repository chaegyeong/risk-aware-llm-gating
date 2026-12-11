#!/bin/bash
#SBATCH --job-name=vg_train
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# 2단계: 노드 하나 8장 DDP (MaxNodes=1 이라 job 당 8장이 상한). 글로벌 배치 = 8 × train.batch_size(8) = 64 윈도우.
#   → configs/default.yaml 의 train.lr 을 2.0e-4 로 올리는 걸 권장 (2장 기준 1e-4 의 2배).
# 나머지 8장은 두 번째 학습(RUN=gate_seed1 EXTRA_ARGS="--margin-d 0.2" 등) 이나 캐싱/평가 job 으로 → 합 16장.
# 재개: RESUME=runs/<run>/last.pt sbatch scripts/slurm/train_gate.sbatch
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
mkdir -p logs
NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
torchrun --standalone --nproc_per_node=$NGPU -m vlmgate.train \
  --config configs/default.yaml --run-name ${RUN:-gate_v1} ${RESUME:+--resume $RESUME} ${EXTRA_ARGS}

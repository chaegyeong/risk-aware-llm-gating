#!/bin/bash
#SBATCH --job-name=vg_v2
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# 사용: RUN=A1_base SPLITS=train_p,train_g SET="gate.l1_reduction=sum" sbatch scripts/slurm/train_v2.sbatch
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
ulimit -n 65536 || ulimit -n 4096; echo "nofile=$(ulimit -n)"
NP=${NP:-$(nvidia-smi -L | wc -l)}
torchrun --nnodes=1 --rdzv_backend=c10d --rdzv_endpoint=localhost:$((29500 + SLURM_JOB_ID % 2000)) --nproc_per_node=$NP -m vlmgate.train_v2 --config configs/adadrive_v2.yaml \
  --run-name $RUN --splits ${SPLITS:-train} ${SET:+--set $SET} ${EXTRA:-}

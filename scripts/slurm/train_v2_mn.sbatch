#!/bin/bash
#SBATCH --job-name=vg_mn
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
ulimit -n 65536 || ulimit -n 4096
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
PORT=$((29500 + SLURM_JOB_ID % 2000))
NP=${NP:-4}
echo "nodes=$SLURM_JOB_NODELIST head=$HEAD np=$NP"
srun --ntasks-per-node=1 bash -c "torchrun --nnodes=$SLURM_NNODES --node_rank=\$SLURM_NODEID --nproc_per_node=$NP --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=$SLURM_JOB_ID -m vlmgate.train_v2 --config configs/adadrive_v2.yaml --run-name $RUN --splits ${SPLITS:-train} ${SET:+--set $SET} ${EXTRA:-}"

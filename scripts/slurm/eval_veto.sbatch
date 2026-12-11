#!/bin/bash
#SBATCH --job-name=ev_veto
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
python -m vlmgate.eval_frames --config configs/default.yaml --run-name $RUN --ckpt runs/G_llm/last.pt --splits val,heldout,extra --veto $VETO $MIS

#!/bin/bash
#SBATCH --job-name=vg_eval
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# 세 모드(0 % / 학습 게이트 / 100 %) 프레임 표 + 지표. CKPT 없으면 초기화 모델로 파이프라인만 검증.
source /data/leecg1219/vlmgate/vlmgate_repro/env.sh
mkdir -p logs
python -m vlmgate.eval_frames --config configs/default.yaml --run ${RUN:-gate_v1} ${CKPT:+--ckpt $CKPT} --splits ${SPLITS:-val,heldout}
python -m vlmgate.metrics --table runs/${RUN:-gate_v1}/frames_val.parquet --out runs/${RUN:-gate_v1}/metrics.json

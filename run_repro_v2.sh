#!/bin/bash
# AdaDrive v2 재현 — 단계 A (이미 캐싱된 52.5만 프레임, 타운 분리 데이터로 빠르게 원인 검증)
#   A1 base   : 논문 설정 그대로 (PMF, Transformer planner, d=0.3, L1 mean)
#   A2 sum    : L1 을 합(sum)으로 → d=0.3 스케일 가설 검증
#   A3 text   : LS-Qformer 에 지시문 조건 (Eq.9·10 의 I_T)
#   A4 fifo   : PMF 대신 FIFO (논문 Fig.5a 비교 재현)
# 각 GPU 4장, 총 16장. 끝나면 heldout(Town07·10) 평가가 자동으로 이어짐.
# 사용 (repo 루트): bash run_repro_v2.sh
set -euo pipefail
cd /data/leecg1219/vlmgate/vlmgate_repro; mkdir -p logs
SPL=train_p,train_g
declare -A SETS=( [A1_base]="" [A2_sum]="gate.l1_reduction=sum" [A3_text]="model.qformer_text=true" [A4_fifo]="model.pmf=false" )
for R in A1_base A2_sum A3_text A4_fifo; do
  J=$(RUN=$R SPLITS=$SPL SET="${SETS[$R]}" sbatch --parsable -J v2_$R scripts/slurm/train_v2.sbatch)
  E=$(RUN=$R SPLITS=heldout sbatch --parsable --array=0-1 --dependency=afterok:$J scripts/slurm/eval_v2.sbatch)
  echo "$R train $J  eval $E"
done
squeue -u $USER

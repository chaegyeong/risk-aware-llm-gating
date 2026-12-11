#!/bin/bash
# 게이트 seed 2·3·4 학습 → 전체 split 평가
# 동시 job ≤ 2: 학습(GPU 2)은 지금, 평가 2개(GPU 1씩)는 round3 평가(108788, 108789)가 끝난 뒤
# 사용: bash run_seeds.sh   (repo 루트)
set -euo pipefail
cd /data/leecg1219/vlmgate/vlmgate_repro
cp -n ../train_seeds.sbatch ../eval_multi.sbatch scripts/slurm/ 2>/dev/null || true
R3="${R3:-108788:108789}"
SPL=val,heldout,extra,heldout_plus,extra_long,extra_long2,unseen_long

T=$(SEEDS="2 3 4" sbatch --parsable scripts/slurm/train_seeds.sbatch)
echo "train seeds 2,3,4: $T"
E1=$(RUNS="G_llm_s2 G_llm_s4" SPLITS=$SPL sbatch --parsable --dependency=afterok:$T:$R3 scripts/slurm/eval_multi.sbatch)
E2=$(RUNS="G_llm_s3" SPLITS=$SPL sbatch --parsable --dependency=afterok:$T:$R3 scripts/slurm/eval_multi.sbatch)
echo "eval s2,s4: $E1 / eval s3: $E2"
squeue -u $USER

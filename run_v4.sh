#!/bin/bash
# v4 재분석: unseen_long 포함 사건 재유도 + 게이트 seed 5개 + planner 2개
# 사용: sbatch run_v4.sh   /  일부만: KEYS="p2" sbatch run_v4.sh   (repo 루트. CPU job — 로그인 노드에서 돌리지 말 것)
#SBATCH --job-name=vg_v4
#SBATCH --partition=batch_ugrad
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source /data/leecg1219/vlmgate/env.sh; conda activate lmdrive
cd /data/leecg1219/vlmgate/vlmgate_repro; source env.sh
set -e
EV=runs/events_v4
[ -f $EV/events.csv ] || python derive_events.py --out $EV --workers 16
COMMON="--events-csv $EV/events.csv --cluster-map $EV/chunk_routes.csv --skip-start-s 5"

# 평가 결과 묶음 (앞 파일 우선; 같은 게이트끼리만 묶음)
declare -A FR
FR[s0]="runs/G_llm_ext/frames_val.parquet runs/G_llm_plus2/frames_val.parquet runs/G_llm_plus3/frames_val.parquet runs/G_llm_unseen/frames_val.parquet"
FR[s1]="runs/G_llm_s1_ext/frames_val.parquet runs/G_llm_s1_plus/frames_val.parquet runs/G_llm_s1_unseen/frames_val.parquet"
for k in 2 3 4; do FR[s$k]="runs/G_llm_s${k}_all/frames_val.parquet"; done
FR[p1]="runs/G_llmP1_all/frames_val.parquet"      # planner seed1 + 게이트 seed0
FR[p2]="runs/G_llmP2_all/frames_val.parquet"      # planner seed2 + 게이트 seed0

for K in ${KEYS:-s0 s1 s2 s3 s4 p1 p2}; do
  echo "=== $K ($(date))"
  python event_utility.py --frames ${FR[$K]} --out runs/eu_v4_$K --strict-only $COMMON > /dev/null
  case $K in s0|p1|p2) PROBE="" ;; *) PROBE="--skip-probe" ;; esac
  python trust_eval.py --frames ${FR[$K]} --unc-frames runs/G_llm_veto/frames_val.parquet \
    --out runs/te_v4_$K --strict-ttc 3 --strata split,length,command $PROBE $COMMON > /dev/null
done
python summarize_v4.py

#!/bin/bash
source /data/leecg1219/vlmgate/env.sh; conda activate lmdrive; cd /data/leecg1219/vlmgate/vlmgate_repro; source env.sh
SC=leaderboard/data/official/all_towns_traffic_scenarios_public.json
w() { until [ $(squeue -u leecg1219 -h | wc -l) -lt 32 ]; do sleep 300; done; }
# 1) LLM 경로: 속도 dropout 두 모델로 LLM 항상 호출 (24잡)
for R in SD1 SDJ; do for K in 0 1 2; do for P in 0 1 2 3; do w
  env -u VG_RESET_ON_INST -u VG_WP_COMP MODE=llm CKPT=runs/$R/last.pt SERVER=model_server_v2.py VG_UNSTUCK=1 FREQ= NAME=${R}_short_llm_r${K}_p$P ROUTES=langauto/benchmark_short_p$P.xml SCEN=$SC sbatch --time=03:00:00 -c 8 --exclude=aurora-g8 -J ${R}l_r${K}p$P cl/run_cl.sbatch
done; done; done
# 2) 단일 게이트 v2: 오프라인 평가 (4 x 4청크)
for R in U1 U2 U3 U4; do w
  RUN=$R CK=last.pt TAG=offval_last VG_CHUNKS=batches/offval.json sbatch --array=0-3 --exclude=aurora-g8 scripts/slurm/eval_v2.sbatch
done
echo "$(date +%H:%M) all submitted"

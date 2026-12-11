#!/bin/bash
# 논문 Fig.5b / Table 1 재현용 closed-loop 묶음 (공식 LangAuto 시나리오 포함).
# 한 번에 12 job (제출 한도 16 안). REP=0,1,2 로 세 번 나눠 제출.
# 사용: CKPT=runs/B1_full/last.pt REP=0 [THETA_THR=0.0123] bash cl/submit_cl_v2.sh
#   THETA_THR: learned 모드의 호출 문턱 (scripts/theta_threshold.py 로 목표 호출률 28% 등에 맞춰 계산). 비우면 0.5 (원래 π)
set -euo pipefail
cd /data/leecg1219/vlmgate/vlmgate_repro
: "${CKPT:?CKPT=runs/<run>/last.pt}"; REP=${REP:-0}
SCEN=${SCEN:-leaderboard/data/official/all_towns_traffic_scenarios_public.json}
for TR in tiny short; do
  for M in learned fast llm "fixed 0.1" "fixed 0.25" "fixed 0.5"; do
    set -- $M; MODE=$1; FREQ=${2:-}
    TT=""; [ "$MODE" = learned ] && TT=${THETA_THR:-}
    NAME=v2_${TR}_${MODE}${FREQ:+_$FREQ}${TT:+_thr}_r$REP
    SERVER=model_server_v2.py CKPT=$CKPT MODE=$MODE FREQ=$FREQ THETA_THR=$TT NAME=$NAME \
      ROUTES=langauto/benchmark_${TR}.xml SCEN=$SCEN sbatch --parsable -J $NAME cl/run_cl.sbatch
  done
done
squeue -u $USER

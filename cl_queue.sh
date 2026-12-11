#!/bin/bash
cd /data/leecg1219/vlmgate/vlmgate_repro
LONG=/data/leecg1219/vlmgate/LMDrive/langauto/benchmark_long.xml
TRS="short tiny"; [ -n "$LONG" ] && TRS="short tiny"
jobs=()
for TR in $TRS; do
  for RUN in C0_full C1_risk; do
    MODES="learned fast llm"; [ $RUN = C1_risk ] && [ $TR != short ] && MODES="learned"
    for M in $MODES; do for REP in 0 1 2; do jobs+=("$RUN $TR $M $REP"); done; done
  done
done
echo "총 ${#jobs[@]} run: $TRS"
for spec in "${jobs[@]}"; do
  set -- $spec; RUN=$1; TR=$2; M=$3; REP=$4; NAME=${RUN}_${TR}_${M}_r$REP
  sacct -n -X -u $USER -S 2026-10-09 --format=JobName%60 | grep -qw "$NAME" && continue
  while ! grep -q "^$RUN " logs/pipeline_ready.txt 2>/dev/null || \
        squeue -h -u $USER -o %j | grep -q "an_$RUN" || \
        [ $(squeue -h -u $USER -o %j | grep -vc "^watch_") -ge 8 ]; do sleep 300; done
  T="06:00:00"; [ $TR = long ] && T="1-12:00:00"
  NAME=${RUN}_${TR}_${M}_r$REP
  SERVER=model_server_v2.py CKPT=runs/$RUN/last.pt MODE=$M FREQ= THETA_THR= NAME=$NAME \
    ROUTES=langauto/benchmark_${TR}.xml SCEN=leaderboard/data/official/all_towns_traffic_scenarios_public.json \
    sbatch --parsable --time=$T -J $NAME cl/run_cl.sbatch >/dev/null && echo "[$(date '+%m/%d %H:%M')] 제출 $NAME"
  sleep 60
done
echo "[$(date '+%m/%d %H:%M')] closed-loop 전부 제출"

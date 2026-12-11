#!/bin/bash
cd /data/leecg1219/vlmgate/vlmgate_repro
jobs=()
for TR in short tiny; do
  for M in learned "fixed 0.25" fast llm; do for REP in 0 1 2; do jobs+=("C0d $TR $M $REP"); done; done
done
for spec in "${jobs[@]}"; do
  set -- $spec; RUN=$1; TR=$2; MODE=$3
  if [ "$MODE" = fixed ]; then FREQ=$4; REP=$5; else FREQ=; REP=$4; fi
  NAME=${RUN}_${TR}_${MODE}${FREQ:+_$FREQ}_r$REP
  sacct -n -X -u $USER -S 2026-10-09 --format=JobName%60 | grep -qw "$NAME" && continue
  while ! grep -q "^$RUN " logs/pipeline_ready.txt || squeue -h -u $USER -o %j | grep -q "an_$RUN" || \
        ! [ -f runs/${RUN}_eval_offval_last_all.parquet ] || [ $(squeue -h -u $USER -o %j | grep -vc "^watch_") -ge 8 ]; do sleep 300; done
  SERVER=model_server_v2.py CKPT=runs/$RUN/last.pt MODE=$MODE FREQ=$FREQ THETA_THR= NAME=$NAME \
    ROUTES=langauto/benchmark_${TR}.xml SCEN=leaderboard/data/official/all_towns_traffic_scenarios_public.json \
    sbatch --parsable --time=06:00:00 -J $NAME cl/run_cl.sbatch >/dev/null && echo "[$(date '+%m/%d %H:%M')] 제출 $NAME"
  sleep 60
done
echo "[$(date '+%m/%d %H:%M')] dq 전부 제출"

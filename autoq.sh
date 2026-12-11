#!/bin/bash
cd /data/leecg1219/vlmgate/vlmgate_repro
SC="SCEN=leaderboard/data/official/all_towns_traffic_scenarios_public.json"
Q=()
for R in 0 1; do for P in 0 1 2 3; do Q+=("C5_short_hybrid_r${R}_p$P|runs/C5_brake/last.pt|hybrid|C5_brake|$P"); done; done
for R in 0 1 2; do for P in 0 1 2 3; do Q+=("C6full_short_learned_r${R}_p$P|runs/C6full_qtext/last.pt|learned|C6full_qtext|$P"); done; done
for item in "${Q[@]}"; do
  IFS='|' read NAME CK MODE DEPN P <<< "$item"
  while [ $(squeue -u $USER -h -r | wc -l) -ge 30 ]; do sleep 120; done
  squeue -u $USER -h -n $NAME | grep -q . && continue
  DEP=$(squeue -u $USER -h -n $DEPN -o %i | head -n 1)
  D=""; [ -n "$DEP" ] && D="--dependency=afterok:$DEP"
  if [ -z "$DEP" ] && [ ! -f "$CK" ]; then echo "$(date +%H:%M) skip $NAME (학습 없음/실패)"; continue; fi
  env SERVER=model_server_v2.py CKPT=$CK MODE=$MODE FREQ= NAME=$NAME ROUTES=langauto/benchmark_short_p$P.xml $SC \
    sbatch --parsable --time=03:00:00 $D -J $NAME cl/run_cl.sbatch && echo "$(date +%H:%M) 제출 $NAME $D"
done
echo "$(date +%H:%M) 끝"

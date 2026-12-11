#!/bin/bash
source /data/leecg1219/vlmgate/env.sh; conda activate lmdrive; cd /data/leecg1219/vlmgate/vlmgate_repro; source env.sh
SC=leaderboard/data/official/all_towns_traffic_scenarios_public.json
for G in G3b15 G3b35 G3b05 G3b45 G3b55 G3b65; do
  until [ -f runs/$G/last.pt ]; do sleep 300; done
  for K in 0 1 2; do for P in 0 1 2 3; do
    until [ $(squeue -u leecg1219 -h -t PD | wc -l) -lt 28 ]; do sleep 300; done
    env -u VG_RESET_ON_INST -u VG_WP_COMP SERVER=model_server_v2.py MODE=navdual CKPT=runs/$G/last.pt CKPT2=runs/L2/ep1.pt THETA_THR=0.458726 VG_UNSTUCK=1 FREQ= NAME=${G}ndb_short_r${K}_p$P ROUTES=langauto/benchmark_short_p$P.xml SCEN=$SC sbatch --time=03:00:00 -c 8 --exclude=aurora-g8,aurora-g7 -J ${G}_r${K}p$P cl/run_cl.sbatch
  done; done
done
echo done >> sweepB.log

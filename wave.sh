#!/bin/bash
# 사용: bash wave.sh 0 3   → b00~b03 각각 dl → cache(2GPU) → purge 사슬 제출 (묶음당 job 3개)
set -euo pipefail
cd /data/leecg1219/vlmgate/vlmgate_repro; mkdir -p logs
for k in $(seq $1 $2); do
  B=$(printf "b%02d" $k)
  D=$(B=$B sbatch --parsable -J dl_$B scripts/slurm/p_dl.sbatch)
  C=$(B=$B sbatch --parsable -J cache_$B --dependency=afterok:$D scripts/slurm/p_cache.sbatch)
  P=$(B=$B sbatch --parsable -J purge_$B --dependency=afterok:$C scripts/slurm/p_purge.sbatch)
  echo "$B  dl $D  cache $C  purge $P"
done
squeue -u $USER -o "%.9i %.14j %.8T %.10M %.20E"

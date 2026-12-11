#!/bin/bash
# 단계 B: 묶음 단위 다운로드(CPU) → 캐싱(GPU 1) 사슬 제출.
#   사용: bash run_stageb.sh 0 3 [첫 캐싱이 기다릴 job id]     → b00~b03 (job 8개)
#   다음 물결: bash run_stageb.sh 4 7 <직전 물결 마지막 cache job id> <직전 마지막 dl job id>
# 규칙: 다운로드는 한 번에 1개(앞 dl 뒤), 캐싱도 1개(앞 cache 뒤), 다운로드는 두 묶음 이상 앞서가지 않음(원본 ≤ ~3묶음 ≈ 300 GB).
# QOS 제출 한도 16 (array 태스크 포함) → 물결당 4묶음(8 job).
set -euo pipefail
cd /data/leecg1219/vlmgate/vlmgate_repro; mkdir -p logs
S=$1; E=$2; WAIT_GPU=${3:-}; PREV_DL=${4:-}
declare -A DL CA
PREV_CA=$WAIT_GPU
for k in $(seq $S $E); do
  B=$(printf "b%02d" $k)
  ids=(); [ -n "$PREV_DL" ] && ids+=("$PREV_DL"); k2=$((k-2)); [ -n "${CA[$k2]:-}" ] && ids+=("${CA[$k2]}")
  dep=""; [ ${#ids[@]} -gt 0 ] && dep="afterany:$(IFS=:; echo "${ids[*]}")"
  DL[$k]=$(B=$B sbatch --parsable ${dep:+--dependency=$dep} -J vgB_dl_$B scripts/slurm/stageb_dl.sbatch)
  cdep="afterok:${DL[$k]}"; [ -n "$PREV_CA" ] && cdep="$cdep,afterany:$PREV_CA"
  CA[$k]=$(B=$B sbatch --parsable --dependency=$cdep -J vgB_cache_$B scripts/slurm/stageb_cache.sbatch)
  echo "$B  dl ${DL[$k]}  cache ${CA[$k]}"
  PREV_DL=${DL[$k]}; PREV_CA=${CA[$k]}
done
echo "다음 물결: bash run_stageb.sh $((E+1)) $((E+4)) $PREV_CA $PREV_DL"
squeue -u $USER

#!/bin/bash
#SBATCH --job-name=vgB_dl
#SBATCH --partition=batch_ugrad
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# 단계 B 묶음 $B (예: b03) — CPU 전용.
#  ① 앞 묶음들 중 캐시 검증된 청크의 원본 삭제 (04 --purge-raw, 안전: 캐시 없는 청크는 안 지움)
#  ② 묶음 $B 다운로드 (02, 순차·HF 동시접속 1)  ③ 프레임 표 (03)
set -eo pipefail
source /data/leecg1219/vlmgate/env.sh
cd /data/leecg1219/vlmgate/vlmgate_repro
: "${B:?B=bNN}"
DR=$(python3 -c "from vlmgate.common import load_config;print(load_config()['paths']['data_root'])")
echo "[$(date)] batch $B start, data_root $DR"; df -h $DR | tail -n 1
for f in $DR/batches/b*.json; do
  p=$(basename $f .json); [ "$p" \< "$B" ] || continue
  VG_CHUNKS=batches/$p.json python3 scripts/04_cache_features.py --purge-raw
done
echo "[$(date)] download $B"
VG_CHUNKS=batches/$B.json python3 scripts/02_download.py || echo "[warn] 02 exit $?"
echo "[$(date)] frame table $B"
VG_CHUNKS=batches/$B.json python3 scripts/03_build_frame_table.py || echo "[warn] 03 exit $?"
echo "[$(date)] batch $B done"; df -h $DR | tail -n 1

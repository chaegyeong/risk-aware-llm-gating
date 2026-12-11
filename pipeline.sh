#!/bin/bash
# 캐싱 완료 → C0(전체 데이터) + C1(전체 데이터 + 위험 항) 학습 → offval 평가 → 사건 분석 → closed-loop 큐
cd /data/leecg1219/vlmgate/vlmgate_repro; source env.sh
log(){ echo "[$(date '+%m/%d %H:%M')] $*"; }
# 1) 캐싱 완료 대기 (full_train 전부 캐시 + cache/purge job 없음)
while :; do
  n=$(python3 -c "
import json,os
from vlmgate.common import load_config, feat_path
cfg=load_config('configs/adadrive_v2.yaml'); r=cfg['paths']['data_root']
tr=json.load(open(os.path.join(r,'full_train.json')))
print(sum(not os.path.exists(feat_path(cfg,c['route'])) for c in tr))")
  q=$(squeue -h -u $USER -o %j | grep -cE "^(dl|cache|purge)_")
  log "캐시 누락 $n, 캐싱 job $q"
  [ "$n" -eq 0 ] && [ "$q" -eq 0 ] && break
  sleep 600
done
# 2) 학습 두 개 동시
C0=$(RUN=C0_full SPLITS=train VG_CHUNKS=full_train.json EXTRA="--init runs/B0_allt/last.pt" SET="train.epochs=2" \
     sbatch --parsable -J C0_full scripts/slurm/train_v2.sbatch)
C1=$(RUN=C1_risk SPLITS=train VG_CHUNKS=full_train.json EXTRA="--init runs/B0_allt/last.pt" \
     SET="train.epochs=2 gate.gamma_risk=2.0 risk.ev_pre=5 risk.ev_post=5 train.lr_gate=1e-4" \
     sbatch --parsable -J C1_risk scripts/slurm/train_v2.sbatch)
log "학습 제출 C0=$C0 C1=$C1"
# 3) 평가(array 4) → 병합+사건 분석
for R in C0_full:$C0 C1_risk:$C1; do
  RUN=${R%%:*}; J=${R##*:}
  E=$(RUN=$RUN TAG=offval_last VG_CHUNKS=batches/offval.json sbatch --parsable --array=0-3 --dependency=afterok:$J -J ev_$RUN scripts/slurm/eval_v2.sbatch)
  A=$(sbatch --parsable -p batch_ugrad --cpus-per-task=4 --mem=32G --time=02:00:00 --dependency=afterok:$E -J an_$RUN -o logs/%x_%j.out --wrap "
    source /data/leecg1219/vlmgate/env.sh; cd /data/leecg1219/vlmgate/vlmgate_repro
    python3 -c \"import pandas as pd,glob; pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('runs/${RUN}_eval_offval_last/*.parquet'))]).to_parquet('runs/${RUN}_eval_offval_last_all.parquet')\"
    echo '== event_tables =='; python3 event_tables.py runs/${RUN}_eval_offval_last_all.parquet
    echo '== event_level =='; python3 event_level.py runs/${RUN}_eval_offval_last_all.parquet")
  log "$RUN 평가 $E 분석 $A"
  echo "$RUN $A" >> logs/pipeline_ready.txt
done
log "closed-loop 큐 시작"; bash cl_queue.sh

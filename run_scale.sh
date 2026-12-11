#!/bin/bash
# 학습 데이터 확장 + 타운 기준 재분할: select_more.py 로 split "train" 청크 추가, patch_train_split.py 적용 후 실행.
#   학습 = Town03·05·06 (planner/게이트 경로 단위 75:25, resplit.py) / 테스트 = Town01·02·04·07·10
#   1) 다운로드 + 프레임 표 (CPU)          → 2) 특징 캐싱 (GPU 1)
#   3) planner 재학습 (GPU 4, 배치 16 = 글로벌 64) → 4) 게이트 학습 (GPU 2) → 5) 전체 split 평가 (GPU 1)
# 각 단계는 앞 단계 성공 후 시작 (afterok). GPU 단계가 시작될 즈음엔 closed-loop job 이 끝나 있어야 함.
# 사용: bash run_scale.sh   (repo 루트)
set -euo pipefail
REPO=/data/leecg1219/vlmgate/vlmgate_repro
cd $REPO; mkdir -p logs
[ -f configs/bs16.yaml ] || { echo "configs/bs16.yaml 없음"; exit 1; }
[ -f resplit.py ] || { echo "resplit.py 없음"; exit 1; }
grep -q train_p vlmgate/train.py || { echo "train.py 패치 안 됨: python patch_train_split.py"; exit 1; }
PRE='source /data/leecg1219/vlmgate/env.sh; conda activate lmdrive; cd '"$REPO"'; source env.sh'
SPL=heldout,heldout_plus,unseen_long   # 테스트 = 처음 보는 타운 (01·02·04·07·10)

J1=$(sbatch --parsable -p batch_ugrad -J vg_dl_big --cpus-per-task=8 --mem=32G --time=2-00:00:00 \
  -o logs/vg_dl_big_%j.out --wrap "bash -c '$PRE; set -e
    python scripts/02_download.py --only-split train
    python scripts/03_build_frame_table.py
    python resplit.py'")
echo "1 download (CPU): $J1"

J2=$(sbatch --parsable -p batch_ugrad -J vg_cache_big --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=2-00:00:00 \
  --dependency=afterok:$J1 -o logs/vg_cache_big_%j.out --wrap "bash -c '$PRE; set -e
    python scripts/04_cache_features.py'")
echo "2 cache (GPU 1): $J2"

J3=$(RUN=P_llm_big EXTRA_ARGS="--config configs/bs16.yaml --stage planner --lora-r 64 --lr-llm 2e-4 --epochs 8 --gate-warmup-epochs 99 --seed 0" \
  sbatch --parsable --gres=gpu:4 --cpus-per-task=24 --mem=128G --time=16:00:00 --dependency=afterok:$J2 scripts/slurm/train_gate.sbatch)
echo "3 planner (GPU 4): $J3"

J4=$(RUN=G_llm_big EXTRA_ARGS="--stage gate --init-ckpt runs/P_llm_big/last.pt --lora-r 64 --auto-d-quantile 0.75 --auto-d-every-epoch --epochs 3 --seed 0" \
  sbatch --parsable --gres=gpu:2 --cpus-per-task=12 --mem=64G --time=08:00:00 --dependency=afterok:$J3 scripts/slurm/train_gate.sbatch)
echo "4 gate (GPU 2): $J4"

J5=$(RUNS="G_llm_big" SPLITS=$SPL sbatch --parsable --time=12:00:00 --dependency=afterok:$J4 scripts/slurm/eval_multi.sbatch)
echo "5 eval (GPU 1): $J5"
squeue -u $USER

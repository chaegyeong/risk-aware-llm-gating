# source env.sh  — aurora 공용 설정. 시스템 경로는 건드리지 않는다.
export VLMGATE_ROOT=/data/leecg1219/vlmgate
export REPRO_ROOT=$VLMGATE_ROOT/vlmgate_repro
export LMDRIVE_CODE=$VLMGATE_ROOT/LMDrive            # git clone https://github.com/opendilab/LMDrive
export DATA_ROOT=$REPRO_ROOT/data                    # chunks.json, raw/, frames/, features/
export RUNS_ROOT=$REPRO_ROOT/runs

# 모든 캐시를 /data 로 (홈 9 GB 보호)
export HF_HOME=$VLMGATE_ROOT/cache/hf
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/hub
export TORCH_HOME=$VLMGATE_ROOT/cache/torch
export PIP_CACHE_DIR=$VLMGATE_ROOT/cache/pip
export TMPDIR=$VLMGATE_ROOT/cache/tmp
# 계산 노드(job 안)에서는 노드 로컬 /tmp 사용 — NFS 위 TMPDIR 은 DataLoader 워커 종료 때 ".nfs... busy" 에러를 낸다
if [ -n "$SLURM_JOB_ID" ]; then export TMPDIR=/tmp/$USER/$SLURM_JOB_ID; fi
export XDG_CACHE_HOME=$VLMGATE_ROOT/cache/xdg
mkdir -p $HF_HUB_CACHE $TORCH_HOME $PIP_CACHE_DIR $TMPDIR $XDG_CACHE_HOME $DATA_ROOT $RUNS_ROOT

# 위 경로 하나로 GPU 프로세스가 홈을 채우지 않게
export TOKENIZERS_PARALLELISM=<직접 입력>
export PYTHONPATH=$REPRO_ROOT:$LMDRIVE_CODE/LAVIS:$LMDRIVE_CODE/vision_encoder:${PYTHONPATH:-}

# conda (Miniforge in vlmgate)
if [ -f $VLMGATE_ROOT/miniforge3/etc/profile.d/conda.sh ]; then
  source $VLMGATE_ROOT/miniforge3/etc/profile.d/conda.sh
  conda activate lmdrive
fi
cd $REPRO_ROOT 2>/dev/null || true

#!/bin/bash
#SBATCH --job-name=vg_cl
#SBATCH --partition=batch_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# closed-loop 한 번: CARLA 서버 + 모델 서버 + leaderboard 를 GPU 1장 안에서. 끝나면(실패 포함) 전부 종료.
# 사용 (repo 루트):
#   MODE=llm  ROUTES=langauto/benchmark_tiny.xml sbatch cl/run_cl.sbatch
#   v2: SERVER=model_server_v2.py CKPT=runs/<run>/last.pt MODE=fixed FREQ=0.25 ...
#   MODE=fast ... / MODE=learned ... / MODE=hybrid TTC_THR=3 ...
#   CKPT=runs/G_llm/last.pt (기본), SCEN=leaderboard/data/scenarios/no_scenarios.json (기본: 사건 없음)
set -u
ROOT=/data/leecg1219/vlmgate
REPO=$ROOT/vlmgate_repro
LM=$ROOT/LMDrive
source $ROOT/env.sh
cd $REPO && source env.sh
PY38=$ROOT/miniforge3/envs/lmdrive/bin/python
PY37=$ROOT/miniforge3/envs/carla37/bin/python

MODE=${MODE:-learned}
CKPT=${CKPT:-runs/G_llm/last.pt}
ROUTES=${ROUTES:-langauto/benchmark_tiny.xml}
SCEN=${SCEN:-leaderboard/data/scenarios/no_scenarios.json}
TTC_THR=${TTC_THR:-3.0}
NAME=${NAME:-$MODE}
# 포트: job ID 기반으로 다른 사용자·다른 job 과 겹치지 않게
PORT=$((20000 + (SLURM_JOB_ID % 1000) * 10))
TM=$((PORT + 5)); VG=$((PORT + 7))
OUT=$REPO/runs/cl/${NAME}_${SLURM_JOB_ID}
mkdir -p $OUT
echo "job $SLURM_JOB_ID mode=$MODE ckpt=$CKPT routes=$ROUTES scen=$SCEN port=$PORT out=$OUT"

CARLA_PID=""; SRV_PID=""
cleanup() {
  echo "[cleanup] $(date)"
  [ -n "$SRV_PID" ] && kill $SRV_PID 2>/dev/null
  [ -n "$CARLA_PID" ] && kill $CARLA_PID 2>/dev/null
  sleep 5
  pkill -9 -u $USER -f "world-port=$PORT" 2>/dev/null
  [ -n "$SRV_PID" ] && kill -9 $SRV_PID 2>/dev/null
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null
}
trap cleanup EXIT INT TERM

# 1) CARLA (오프스크린 GPU 렌더링)
cd $ROOT/carla
DISPLAY= SDL_VIDEODRIVER=offscreen ./CarlaUE4.sh -opengl -nosound -world-port=$PORT > $OUT/carla.log 2>&1 &
CARLA_PID=$!

# 2) 모델 서버
cd $REPO
$PY38 -u cl/${SERVER:-model_server.py} --ckpt $CKPT --mode $MODE --ttc-thr $TTC_THR --port $VG ${FREQ:+--freq $FREQ} ${THETA_THR:+--theta-thr $THETA_THR} ${FUSE:+--fuse $FUSE} ${RISK_TEXT:+--risk-text} ${CKPT2:+--ckpt2 $CKPT2} ${ADAPTER_SEL:+--adapter-sel $ADAPTER_SEL} ${SEL_THR:+--sel-thr $SEL_THR} ${ADAPTER:+--adapter $ADAPTER} ${SEL_MODE:+--sel-mode $SEL_MODE} ${SEL_CALL_THR:+--sel-call-thr $SEL_CALL_THR} \
  --ready-file $OUT/server.ready > $OUT/server.log 2>&1 &
SRV_PID=$!

for i in $(seq 1 120); do
  [ -f $OUT/server.ready ] && break
  kill -0 $SRV_PID 2>/dev/null || { echo "모델 서버 죽음"; tail -30 $OUT/server.log; exit 1; }
  sleep 5
done
[ -f $OUT/server.ready ] || { echo "모델 서버 준비 시간 초과"; exit 1; }
sleep 20
kill -0 $CARLA_PID 2>/dev/null || { echo "CARLA 죽음"; tail -30 $OUT/carla.log; exit 1; }
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# 3) leaderboard (carla37)
cd $LM
export PYTHONPATH=$ROOT/carla/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg:$ROOT/carla/PythonAPI:$ROOT/carla/PythonAPI/carla:$LM/leaderboard:$LM/leaderboard/team_code:$LM/scenario_runner:$REPO/cl
export VG_PORT=$VG VG_LOG=$OUT
export VG_WP_FLIP=${VG_WP_FLIP:-0} VG_WP_DT=${VG_WP_DT:-0.5}
export CHALLENGE_TRACK_CODENAME=SENSORS
$PY37 -u leaderboard/leaderboard/leaderboard_evaluator.py \
  --scenarios=$SCEN --routes=$ROUTES --repetitions=1 --track=SENSORS \
  --checkpoint=$OUT/result.json --agent=$REPO/cl/gate_agent.py --agent-config=none \
  --debug=0 --resume=False --port=$PORT --trafficManagerPort=$TM --timeout=600
echo "leaderboard exit $?"
$PY38 $REPO/cl/summarize_cl.py $OUT

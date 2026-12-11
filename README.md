# 위험 인지 LLM 호출 게이트 (Risk-Aware LLM Gating)

LLM 기반 자율주행에서 **위험도와 호출 예산을 고려해 LLM 을 선택적으로 호출**하는 게이트를 구현하고, CARLA LangAuto 벤치마크에서 평가한 코드입니다.

AdaDrive (ICCV 2025)의 학습형 호출 게이트를 재구현한 뒤, 게이트가 **위험한 상황**을 구별하지 못한다는 점을 정량적으로 확인했습니다. 이를 보완하기 위해 위험 벌점과 호출 예산으로 학습한 **위험 게이트**를 추가하고, 지시문에 따라 두 게이트를 나눠 쓰는 **이중 게이트**를 제안합니다.

> 경희대학교 소프트웨어융합학과 캡스톤디자인 · VSLab

---

## 핵심 결과

| | 재현 AdaDrive | **제안 (이중 게이트)** |
|---|---|---|
| LLM 호출률 (closed-loop) | 22.0 % | **17.3 %** |
| 프레임당 LLM 연산량 | 약 182 GFLOPs | **약 143 GFLOPs (−21 %)** |
| 보행자 접근 구별 AUROC (open-loop) | 0.31 | **0.92** |
| 근접 위험 구별 AUROC (closed-loop) | 0.46 | **0.71** |
| 평소 대비 근접 위험 호출 비율 | 1.2 배 | **2.3 배** |
| 주행 점수 DS / RC / IS | 60.1 / 76.4 / 0.757 | 60.8 / 77.4 / 0.778 |

- **결론:** 더 적은 호출로 주행 성능을 유지하면서, 호출을 평소 구간에서 위험 쪽으로 재배분했습니다.
- **주의:** DS·RC·IS 차이는 통계적으로 유의하지 않습니다. 따라서 "주행 성능 향상"이 아니라 "유지"입니다.

---

## 배경: 위험 ≠ 복잡

AdaDrive 는 매 프레임 실행되는 가벼운 플래너(fast path)와, 필요할 때만 부르는 LLM(slow path)으로 구성됩니다. 둘 사이의 게이트(Connector-W)가 매 프레임 LLM 호출 여부를 결정합니다.

이 게이트는 **"LLM 을 섞었을 때 경로 오차가 줄어드는 프레임"** 을 기준으로 학습됩니다. 그 결과 교차로처럼 길 찾기가 복잡한 곳에서는 잘 호출하지만(교차로 AUROC 0.74), 보행자가 끼어드는 것 같은 위험 상황은 무작위보다도 구별하지 못했습니다(보행자 접근 AUROC 0.31).

---

## 방법

### 1. 게이트 구조 (두 게이트 공통)

```
θ_T = softmax(MLP(f′_T))₁          # 호출 점수 (0~1), MLP 256→128→2 (약 3.4만 파라미터)
call_T = 𝟙[θ_T > τ]                # 문턱을 넘으면 LLM 호출
W_T = P(f′_T + c·f″_T)             # 플래너 입력: 빠른 경로 특징 f′ + LLM 출력 f″
```

### 2. 위험 게이트 손실 (제안)

```
ℒ_gate = ℒ_ada + γ_r·(1/N)Σ_t r_t(1 − π_t) + w_B·((1/N)Σ_t π_t − B)²
r_t = 𝟙[TTC_t ≤ 3 s],  γ_r = 1,  B = 0.25,  w_B = 10
```

| 항 | 역할 |
|---|---|
| ℒ_ada | AdaDrive 원 손실. LLM 이 경로를 개선하는 프레임에서 호출 |
| 위험 벌점 | 보행자·차량과의 충돌 예상 시간(TTC)이 3 초 이하인데 호출하지 않으면 벌점 |
| 호출 예산 | 평균 호출률을 B 에 맞춰 "항상 호출"로 붕괴하는 것을 방지 (B 는 학습 데이터의 위험 프레임 비율 약 0.25) |

### 3. 학습 순서

1. **AdaDrive 재현 (L2):** LS-Qformer, Connector-W, LLM(TinyLLaMA + LoRA), 플래너를 함께 학습합니다. 손실은 ℒ_fast + ℒ_llm + ℒ_fuse + ℒ_ada 입니다.
2. **위험 LoRA (D1):** LLM 에 위험 전용 LoRA 어댑터를 추가하고, 위험 샘플로 어댑터만 학습합니다.
3. **위험 게이트 (G3):** D1 에서 시작해 **게이트만** 6,000 스텝 학습합니다. 나머지 모듈은 고정하고, 위험 프레임 비중을 높인 데이터를 사용합니다(학습률 3e-4).

### 4. 주행: 이중 게이트 (navdual)

| 구간 | 게이트 | 문턱 τ | 합성 계수 c | LLM |
|---|---|---|---|---|
| 지시 구간 (`lane`, `left`, `right` 포함) | AdaDrive 게이트 | 0.5 | θ | 기본 LoRA |
| 그 외 구간 | 위험 게이트 | 0.459 | 1 | 위험 LoRA |

τ = 0.459 는 결과를 보기 전에 검증셋에서 정했습니다. 전체 호출률이 재현과 비슷해지는 값입니다.

---

## 상세 결과

### Open-loop: 위험 유형별 AUROC (검증셋)

| 위험 유형 | 재현 | 대조군 (위험 벌점 없음) | 제안 |
|---|---|---|---|
| 보행자 접근 (TTC) | 0.31 | 0.49 | **0.92** |
| 보행자 경로 내 진입 | 0.08 | 0.31 | **0.87** |
| 보행자 끼어들기 | 0.51 | 0.55 | **0.77** |
| 자전거 | 0.51 | 0.67 | **0.76** |
| 차량 접근 (TTC) | 0.49 | 0.55 | **0.66** |
| 차량 경로 내 진입 | 0.42 | 0.62 | **0.76** |
| 급감속 | 0.45 | 0.55 | **0.86** |
| 교차로 (참고) | **0.74** | 0.60 | 0.53 |

### Closed-loop: 상황별 호출률 (LangAuto Short, 16 경로 × 3 회)

| 구성 | τ | 전체 | 평소 | 지시 수행 | 근접 위험 | 평소 대비 근접 | DS |
|---|---|---|---|---|---|---|---|
| 재현 | — | 22.0 % | 11.7 % | 36.8 % | 14.5 % | 1.2× | 60.1 |
| **제안** | **0.459** | **17.3 %** | **5.3 %** | 32.7 % | 12.0 % | **2.3×** | **60.8** |
| 제안 | 0.426 | 19.3 % | 7.7 % | 33.3 % | 16.7 % | 2.2× | 57.8 |
| 제안 | 0.40 | 25.7 % | 10.9 % | 45.1 % | 23.7 % | 2.2× | 58.6 |

- 근접 위험: 보행자 8 m 이내, 또는 이륜차 10 m 이내이면서 TTC ≤ 2 s
- 지시 수행: 지시문에 `lane`, `left`, `right` 포함
- τ = 0.426 에서는 재현보다 적은 예산(19.3 %)으로 근접 위험 호출률이 재현을 넘습니다(16.7 % > 14.5 %).
- 모든 문턱에서 DS 는 재현과 유의한 차이가 없습니다.

### 플래너 합성 가중치 (a·f′ + c·f″) 분석

빠른 경로 가중치 a 와 LLM 가중치 c 를 바꿔 검증셋 경로 오차를 측정했습니다. a = 1, c = 1~1.5 가 최적이었고, 이는 기존 설정과 같습니다. 게이트가 호출한 프레임에서 LLM 합성은 경로 오차를 약 17 % 줄였습니다.

---

## 한계

- **안전 지표:** IS 와 km 당 위반 수는 재현과 유의한 차이가 없습니다. 위험 순간에 LLM 을 더 부르는 것만으로는 안전이 좋아지지 않았고, LLM 경로 자체의 위험 대응 능력이 한계입니다.
- **자전거:** 위험 라벨이 보행자·차량 TTC 기준이라, 주행 중 자전거 사건의 호출은 오히려 줄었습니다.
- **재현 수준:** 재현 DS(60.1)는 원 논문(70.6)보다 낮습니다. 이 재현에서는 LS-Qformer 에 지시문을 넣지 않았습니다(넣은 설정이 closed-loop 에서 더 낮았음).
- **규칙 의존:** 이중 게이트는 지시문 정규식으로 게이트를 고르고, 두 모델을 함께 씁니다. 하나의 게이트로 합치는 시도(구간별 예산 학습, 증류, 두 헤드 OR 결합)는 같은 예산에서 재배분 효과를 유지하지 못했습니다.
- **반복 수:** closed-loop 결과는 3 회 주행 기준입니다.

---

## 레포 구조

```
vlmgate/              모델·학습·평가 코드
  model.py            LS-Qformer, LLM(LoRA, 위험 어댑터) 등 구성 요소
  model_v2.py         AdaDrive 재현 모델, 게이트, 손실(loss_v2: 위험 벌점·호출 예산)
  train_v2.py         학습 (--train-only gate / risk_lora 등)
  eval_v2.py          open-loop 평가 (구간별 parquet 저장)
  data.py, common.py  데이터 로더, 공통 유틸 (VG_CHUNKS 로 구간 목록 지정)
cl/                   closed-loop 주행 (CARLA)
  model_server_v2.py  모델 서버 (MODE=learned / llm / fast / navdual)
  gate_agent.py       CARLA 에이전트 (프레임 로그 steps_*.jsonl 기록)
  run_cl.sbatch       주행 1 회 (Slurm)
scripts/              데이터 준비·평가 보조 스크립트, Slurm 스크립트
*.py (루트)           결과 집계·그림 스크립트 (shortcmp_g.py, callsit.py 등)
benchmarks/langauto/  LangAuto Short 경로 분할 (p0~p3)
env.example.sh        환경 변수 예시
```

체크포인트(`runs/`), 데이터(`data/`), 로그(`logs/`)는 용량 문제로 포함하지 않았습니다.

---

## 실행 방법

### 1. 환경

- Python 3.8, PyTorch 2.0.1, CARLA 0.9.10.1 (LMDrive 환경 기준)
- [LMDrive](https://github.com/opendilab/LMDrive) 저장소와 환경을 먼저 설치합니다. `requirements-conda.txt` 에 실제 사용한 패키지 목록이 있습니다.
- `env.example.sh` 를 `env.sh` 로 복사해 경로를 수정한 뒤 `source env.sh` 합니다.

### 2. 데이터

- 학습·open-loop 평가: LMDrive 데이터셋 (CARLA, 약 466 만 프레임)
- 위험 라벨: 데이터셋의 주변 행위자 정보(actors_data)로 TTC 를 계산합니다.
- 구간 목록 파일은 `VG_CHUNKS` 환경 변수로 지정합니다(경로는 `data/` 기준, 예: `batches/offval.json`).

### 3. Open-loop 평가

```bash
RUN=L2 CK=ep1.pt TAG=offval_ep1 VG_CHUNKS=batches/offval.json \
  sbatch --array=0-3 scripts/slurm/eval_v2.sbatch
```

### 4. Closed-loop 주행 (이중 게이트, 1 회 × 4 분할)

```bash
SC=leaderboard/data/official/all_towns_traffic_scenarios_public.json
for P in 0 1 2 3; do
  N=G3ndb_short_r0_p$P
  SERVER=model_server_v2.py MODE=navdual CKPT=runs/G3/last.pt CKPT2=runs/L2/ep1.pt \
  THETA_THR=0.458726 ADAPTER=default VG_UNSTUCK=1 FREQ= \
  NAME=$N ROUTES=langauto/benchmark_short_p$P.xml SCEN=$SC \
  sbatch --time=03:00:00 -J $N cl/run_cl.sbatch
done
```

### 5. 결과 집계

```bash
BASE=L2ep1u2_short_learned TAGS=G3ndb_short RUNS=012 python3 shortcmp_g.py   # DS·RC·IS 짝 비교 (95% CI)
```

---

## 참고 문헌

- S. Zhang et al., "AdaDrive: Self-Adaptive Slow-Fast System for Language-Grounded Autonomous Driving," ICCV 2025.
- H. Shao et al., "LMDrive: Closed-Loop End-to-End Driving with Large Language Models," CVPR 2024.
- A. Dosovitskiy et al., "CARLA: An Open Urban Driving Simulator," CoRL 2017.

본 코드는 AdaDrive 를 논문 기술에 따라 재구현한 것이며, 공식 구현이 아닙니다. LMDrive 의 코드와 데이터셋은 해당 저장소의 라이선스를 따릅니다.

## 사사

본 연구는 과학기술정보통신부 및 정보통신기획평가원의 2026년도 SW중심대학사업의 결과로 수행되었음(2023-0-00042).

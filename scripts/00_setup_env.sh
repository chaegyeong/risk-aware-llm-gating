#!/usr/bin/env bash
# 로그인 노드에서 실행 (CPU 만 사용). lmdrive env (py3.8, torch 2.0.1) 위에 필요한 것만 얹는다.
set -euo pipefail
source "$(dirname "$0")/../env.sh"

# 1) LMDrive 코드 (인코더 정의 + timm 포크)
if [ ! -d "$LMDRIVE_CODE" ]; then
  git clone --depth 1 https://github.com/opendilab/LMDrive "$LMDRIVE_CODE"
fi
# LMDrive 의 vision_encoder 는 timm 포크다. 시스템 timm 과 충돌하지 않게 editable 로 env 안에만 설치.
pip install -e "$LMDRIVE_CODE/vision_encoder" --no-deps

# 2) 파이썬 의존성 (torch 는 env 에 이미 있음: 2.0.1)
pip install \
  "transformers==4.36.2" "peft==0.7.1" "accelerate==0.25.0" \
  "huggingface_hub>=0.20" "sentencepiece" "protobuf<4" \
  "pandas" "pyarrow" "scipy" "scikit-learn" "pyyaml" "tqdm" "einops" "Pillow" "tensorboard"

# 선택: 8-bit Adam / full-finetune 용. LoRA 기본이면 없어도 됨.
pip install "bitsandbytes==0.41.3" || echo "[warn] bitsandbytes 설치 실패 — LoRA 기본 경로에는 필요 없음"

# 3) 인코더 체크포인트 (약 100 MB)
python - <<'EOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("OpenDILabCommunity/LMDrive-vision-encoder-r50-v1.0",
                      local_dir=os.path.join(os.environ["VLMGATE_ROOT"], "ckpt", "vision-encoder-r50"))
print("encoder ckpt dir:", p, os.listdir(p))
EOF

# 4) TinyLlama (약 2.2 GB). 토크나이저+가중치. HF 캐시는 /data 로 리다이렉트됨.
python - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("TinyLlama/TinyLlama-1.1B-Chat-v1.0", allow_patterns=["*.json","*.model","*.safetensors"])
print("tinyllama:", p)
EOF

# 5) 데이터셋 인덱스 파일 3개 (수십 MB)
python - <<'EOF'
import os
from huggingface_hub import hf_hub_download
root = os.path.join(os.environ["DATA_ROOT"], "index")
os.makedirs(root, exist_ok=True)
for f in ["navigation_instruction_list.txt", "notice_instruction_list.json", "dataset_index.txt"]:
    hf_hub_download("OpenDILabCommunity/LMDrive", f, repo_type="dataset", local_dir=root)
    print("ok", f)
EOF

# 6) 인코더 안의 resnet50d 는 생성 시 timm 사전학습 가중치를 내려받는다 → 로그인 노드에서 한 번 만들어 TORCH_HOME 에 캐시
#    (계산 노드는 인터넷이 없을 수 있음). 우리 체크포인트를 strict 로 덮어쓰므로 실제로는 쓰이지 않는다.
python -c "from timm import create_model; m=create_model('memfuser_baseline_e1d3_return_feature'); print('encoder built, params', sum(p.numel() for p in m.parameters())/1e6, 'M')"
python -c "import torchvision; print('torchvision', torchvision.__version__)"

python -c "import torch, timm, transformers, peft; print('torch', torch.__version__, 'timm(LMDrive fork)', timm.__version__, 'transformers', transformers.__version__)"
echo "[done] env ready"

"""LMDrive frozen 비전 인코더 (memfuser_baseline_e1d3_return_feature) 로드 + 프레임 전처리.

전처리는 LMDrive/LAVIS/lavis/datasets/datasets/{carla_dataset_llm.py, transforms_carla_factory.py} 를 그대로 옮긴 것.
출력: 프레임당 (106, 256) = BEV 10×10 토큰 100 + 신호등 1 + 웨이포인트 쿼리 5.
"""
import os
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_TOKENS, FEAT_DIM = 106, 256


class Resize2FixedSize:
    def __init__(self, size):
        self.size = size

    def __call__(self, im):
        return im.resize(self.size)


def _tf(fixed, crop):
    t = [Resize2FixedSize(fixed)] if fixed else []
    t += [transforms.CenterCrop(crop), transforms.ToTensor(),
          transforms.Normalize(mean=torch.tensor(IMAGENET_MEAN), std=torch.tensor(IMAGENET_STD))]
    return transforms.Compose(t)


TF_FRONT = _tf((341, 256), 224)        # input_rgb_size=224
TF_MULTI = _tf((195, 146), 128)        # input_multi_view_size=128
TF_CENTER = _tf(None, 128)             # need_scale=False → 중앙 128 crop


def rotate_lidar(lidar, angle):
    r = np.deg2rad(angle)
    return lidar @ [[np.cos(r), np.sin(r), 0, 0], [-np.sin(r), np.cos(r), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def lidar_to_raw_features(lidar_xyzr, rng):
    idx = (lidar_xyzr[:, 0] > -1.2) & (lidar_xyzr[:, 0] < 1.2) & (lidar_xyzr[:, 1] > -1.2) & (lidar_xyzr[:, 1] < 1.2)
    lidar_xyzr = lidar_xyzr[~idx]
    lidar_xyzr = lidar_xyzr[rng.permutation(len(lidar_xyzr))]
    out = np.zeros((40000, 4), dtype=np.float32)
    n = min(40000, len(lidar_xyzr))
    out[:n, :4] = lidar_xyzr[:n]
    out[np.isinf(out)] = 0
    out[np.isnan(out)] = 0
    return rotate_lidar(out, -90).astype(np.float32), n


def load_views(route_dir, frame):
    """rgb_full (4뷰 세로 스택) 또는 개별 rgb_* 폴더 → PIL 4장 (front,left,right,rear)."""
    p_full = os.path.join(route_dir, "rgb_full", "%04d.jpg" % frame)
    if os.path.exists(p_full):
        im = Image.open(p_full).convert("RGB")
        W, H = im.size
        h = H // 4
        return [im.crop((0, k * h, W, (k + 1) * h)) for k in range(4)]
    return [Image.open(os.path.join(route_dir, d, "%04d.jpg" % frame)).convert("RGB")
            for d in ("rgb_front", "rgb_left", "rgb_right", "rgb_rear")]


def load_frame(route_dir, frame, speed, rng=None):
    rng = rng or np.random.default_rng(frame)
    front, left, right, rear = load_views(route_dir, frame)
    lf = np.load(os.path.join(route_dir, "lidar", "%04d.npy" % frame), allow_pickle=True)[..., :4]
    lb = np.load(os.path.join(route_dir, "lidar_odd", "%04d.npy" % max(frame - 1, 0)), allow_pickle=True)[..., :4]
    lidar, n = lidar_to_raw_features(np.concatenate([lf, lb]).astype(np.float32), rng)
    return dict(rgb_front=TF_FRONT(front), rgb_center=TF_CENTER(front),
                rgb_left=TF_MULTI(left), rgb_right=TF_MULTI(right), rgb_rear=TF_MULTI(rear),
                lidar=torch.from_numpy(lidar), num_points=torch.tensor(n), velocity=torch.tensor(float(speed)))


def load_encoder(ckpt_path, device="cuda"):
    """LMDrive timm 포크의 create_model 로 인코더를 만들고 sensor_pretrain.pth.tar.r50 을 strict 로드."""
    from timm import create_model  # LMDrive/vision_encoder 의 포크 (pip install -e)
    m = create_model("memfuser_baseline_e1d3_return_feature")
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def encode_batch(model, batch, device="cuda"):
    x = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.float16, enabled=(device != "cpu")):
        f = model(x)  # (B, 106, 256)
    assert f.shape[-2:] == (N_TOKENS, FEAT_DIM), f.shape
    return f.float()

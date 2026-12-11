#!/usr/bin/env python
"""closed-loop 모델 서버 (lmdrive env, py3.8, GPU).

CARLA 에이전트(carla37, py3.7)가 매 모델 스텝(10 Hz)마다 센서를 보내면
frozen 인코더 → LS-Qformer → TinyLlama slow path → 게이트 → 플래너 를 돌려 웨이포인트를 돌려준다.

윈도우: 10 Hz 특징 버퍼에서 sample_interval(2) 간격으로 최근 k(10) 프레임 = 5 Hz · 2 s (학습과 동일).
매 스텝 윈도우 전체를 다시 계산하고 마지막 프레임 출력을 쓴다 (학습 윈도우의 끝 위치와 같은 조건).

게이트 모드 (--mode)
  fast    : θ≡0  (LLM 0 %)
  llm     : θ≡1  (LLM 100 %)
  learned : 학습 게이트 (p_call > 0.5)
  hybrid  : learned OR (TTC ≤ --ttc-thr)   ← 위험 우선: 학습 게이트 + 위험 순간 강제 호출
  ttc     : TTC ≤ --ttc-thr 일 때만

프로토콜: multiprocessing.connection (pickle protocol 4, 파이썬 버전 간 호환). 배열은 (bytes, shape, dtype) 로 주고받는다.
"""
import argparse
import collections
import os
import sys
import time
from multiprocessing.connection import Listener

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vlmgate.common import load_config  # noqa: E402
from vlmgate import encoder as enc  # noqa: E402
from vlmgate.model import AdaGate  # noqa: E402


def arr(p):
    b, shape, dt = p
    return np.frombuffer(b, dtype=dt).reshape(shape)


class Server:
    def __init__(self, a):
        cfg = load_config(a.config)
        ck = torch.load(a.ckpt, map_location="cpu")
        for key in ("text_oracle", "lora_r", "lora_alpha", "risk_channel"):
            if key in ck.get("cfg", {}).get("model", {}):
                cfg["model"][key] = ck["cfg"]["model"][key]
        assert not cfg["model"].get("text_oracle"), "text_oracle 체크포인트는 closed-loop 미지원 (nav_cls 필요)"
        self.model = AdaGate(cfg).cuda().eval()
        miss, unexp = self.model.load_state_dict(ck["model"], strict=False)
        print(f"[server] {a.ckpt} missing {len(miss)} unexpected {len(unexp)} mode={a.mode} ttc_thr={a.ttc_thr}", flush=True)
        self.enc = enc.load_encoder(cfg["paths"]["encoder_ckpt"], "cuda")
        self.k, self.si = cfg["data"]["window_k"], cfg["data"]["sample_interval"]
        self.mode, self.ttc_thr = a.mode, a.ttc_thr
        self.reset()

    def reset(self):
        n = (self.k - 1) * self.si + 1
        self.feats = collections.deque(maxlen=n)
        self.speed = collections.deque(maxlen=n)
        self.risk = collections.deque(maxlen=n)
        self.rng = np.random.default_rng(0)

    def preprocess(self, m):
        front = Image.fromarray(arr(m["rgb_front"]))
        left, right, rear = (Image.fromarray(arr(m[k])) for k in ("rgb_left", "rgb_right", "rgb_rear"))
        lidar, n = enc.lidar_to_raw_features(arr(m["lidar"]).astype(np.float32), self.rng)
        d = dict(rgb_front=enc.TF_FRONT(front),
                 rgb_center=enc.TF_CENTER(front.resize((800, 600))),     # LMDriveAgent 와 동일: 800×600 로 줄인 뒤 중앙 128
                 rgb_left=enc.TF_MULTI(left), rgb_right=enc.TF_MULTI(right), rgb_rear=enc.TF_MULTI(rear),
                 lidar=torch.from_numpy(lidar), num_points=torch.tensor(n), velocity=torch.tensor(float(m["speed"])))
        return {k: v[None] for k, v in d.items()}

    @torch.no_grad()
    def step(self, m):
        f = enc.encode_batch(self.enc, self.preprocess(m), "cuda")          # (1,106,256)
        self.feats.append(f[0])
        self.speed.append(float(m["speed"]))
        self.risk.append(float(m.get("ttc", 1e9)) <= self.ttc_thr)
        idx = list(range(len(self.feats) - 1, -1, -self.si))[:self.k][::-1]
        Fw = torch.stack([self.feats[i] for i in idx])[None]                # (1,k',106,256)
        sp = torch.tensor([[self.speed[i] for i in idx]], device="cuda")
        rk = [self.risk[i] for i in idx]
        M = self.model
        tp = torch.zeros(1, 2, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mem = M.qformer.init_memory(1)
            fps = []
            for t in range(len(idx)):
                fp, mem = M.qformer(Fw[:, t], mem)
                fps.append(fp)
            fpp = M.slow(torch.stack(fps, 1), [m["text"]])                 # (1,k',n_q,D)
            mem = M.qformer.init_memory(1)
            for t in range(len(idx)):
                fp, mem = M.qformer(Fw[:, t], mem)
                p_call = F.softmax(M.gate(fp).float(), -1)[:, 1]
                learned = (p_call > 0.5).float()
                r = torch.tensor([float(rk[t])], device="cuda")
                theta = {"fast": torch.zeros_like(learned), "llm": torch.ones_like(learned), "learned": learned,
                         "hybrid": torch.maximum(learned, r), "ttc": r}[self.mode]
                W = M.planner(fp + theta[:, None, None] * fpp[:, t], tp, sp[:, t])
                mem = mem + theta[:, None, None] * M.inject(fpp[:, t])
        return {"wp": W[0].float().cpu().numpy().tolist(), "theta": float(theta[0]),
                "p_call": float(p_call[0]), "learned": float(learned[0]), "risk": bool(rk[-1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs/default.yaml"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", default="learned", choices=["fast", "llm", "learned", "hybrid", "ttc"])
    ap.add_argument("--ttc-thr", type=float, default=3.0)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ready-file", required=True)
    a = ap.parse_args()
    srv = Server(a)
    lis = Listener(("localhost", a.port), authkey=b"vlmgate")
    open(a.ready_file, "w").write(str(os.getpid()))
    print(f"[server] ready on {a.port}", flush=True)
    n, t0 = 0, time.time()
    while True:
        conn = lis.accept()
        while True:
            try:
                m = conn.recv()
            except (EOFError, ConnectionResetError):
                break
            cmd = m.get("cmd")
            if cmd == "reset":
                srv.reset(); conn.send({"ok": 1}); continue
            if cmd == "quit":
                conn.send({"ok": 1}); return
            conn.send(srv.step(m))
            n += 1
            if n % 500 == 0:
                print(f"[server] {n} steps, {(time.time() - t0) / n * 1000:.0f} ms/step", flush=True)


if __name__ == "__main__":
    main()

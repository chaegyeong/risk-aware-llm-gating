import os, re
#!/usr/bin/env python
"""closed-loop 모델 서버 v2 (AdaDriveV2, 스트리밍).

v1 과 차이: 윈도우 재계산이 아니라 논문 구조대로 상태(LS-Qformer 메모리, PMF 버퍼)를 유지하며 5 Hz 로 한 프레임씩 진행.
에이전트는 10 Hz 로 요청 → 짝수 스텝에서만 모델을 돌리고 홀수 스텝은 직전 웨이포인트를 그대로 돌려준다 (학습과 같은 5 Hz).
LLM 은 호출될 때만 실행 (논문의 효율 구조).

--mode fast | llm | learned | fixed (--freq) | hybrid (learned OR TTC≤thr) | ttc
"""
import argparse, os, sys, time
from multiprocessing.connection import Listener

import numpy as np
import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vlmgate.common import load_config  # noqa: E402
from vlmgate import encoder as enc  # noqa: E402
from vlmgate.model_v2 import AdaDriveV2  # noqa: E402


def arr(p):
    b, shape, dt = p
    return np.frombuffer(b, dtype=dt).reshape(shape)


def _spf(m):
    v = float(m["speed"]); fl = float(os.environ.get("VG_SPEED_FLOOR", "0"))
    return fl if (fl > 0 and v < 0.1) else v

class Server:
    def __init__(self, a):
        ck = torch.load(a.ckpt, map_location="cpu")
        cfg = ck["cfg"]
        cfg["paths"] = load_config(os.path.join(REPO, "configs/adadrive_v2.yaml"))["paths"]
        self.model = AdaDriveV2(cfg).cuda().eval()
        miss, unexp = self.model.load_state_dict(ck["model"], strict=False)
        if a.adapter_sel:   # adapter 선택기 (npz: w (D,), b) → 호출 시 p_risk>thr 면 위험 adapter
            z = np.load(a.adapter_sel); self.model.sel_w = torch.tensor(z["w"], dtype=torch.float32, device="cuda")
            self.model.sel_b, self.model.sel_thr = float(z["b"]), a.sel_thr
            self.model.sel_mode, self.model.sel_call_thr = a.sel_mode, a.sel_call_thr
            print(f"[server] adapter selector {a.adapter_sel} thr={a.sel_thr}", flush=True)
        if a.adapter:       # 고정 adapter (오라클/상한 실험용)
            self.model.slow.use_adapter(a.adapter); print(f"[server] fixed adapter {a.adapter}", flush=True)
        print(f"[server] {a.ckpt} missing {len(miss)} unexpected {len(unexp)} mode={a.mode} freq={a.freq} theta_thr={a.theta_thr} fuse={a.fuse}", flush=True)
        self.model2 = None
        if a.ckpt2:
            ck2 = torch.load(a.ckpt2, map_location="cpu"); cfg2 = ck2["cfg"]; cfg2["paths"] = cfg["paths"]
            self.model2 = AdaDriveV2(cfg2).cuda().eval()
            m2, u2 = self.model2.load_state_dict(ck2["model"], strict=False)
            print(f"[server] ckpt2 {a.ckpt2} missing {len(m2)} unexpected {len(u2)}", flush=True)
        self.enc = enc.load_encoder(cfg["paths"]["encoder_ckpt"], "cuda")
        self.si = cfg["data"]["sample_interval"]
        self.mode, self.freq, self.ttc_thr, self.thr, self.fuse, self.risk_text = a.mode, a.freq, a.ttc_thr, a.theta_thr, a.fuse, a.risk_text
        self.reset()

    def reset(self):
        self.state = self.model.new_state(1, "cuda")
        self.state2 = self.model2.new_state(1, "cuda") if self.model2 is not None else None
        self.n, self.last, self.rng = 0, None, np.random.default_rng(0)
        self._dl_n, self._dl_left = 0, 0

    def preprocess(self, m):
        front = Image.fromarray(arr(m["rgb_front"]))
        left, right, rear = (Image.fromarray(arr(m[k])) for k in ("rgb_left", "rgb_right", "rgb_rear"))
        lidar, n = enc.lidar_to_raw_features(arr(m["lidar"]).astype(np.float32), self.rng)
        d = dict(rgb_front=enc.TF_FRONT(front), rgb_center=enc.TF_CENTER(front.resize((800, 600))),
                 rgb_left=enc.TF_MULTI(left), rgb_right=enc.TF_MULTI(right), rgb_rear=enc.TF_MULTI(rear),
                 lidar=torch.from_numpy(lidar), num_points=torch.tensor(n), velocity=torch.tensor(float(m["speed"])))
        return {k: v[None] for k, v in d.items()}

    @torch.no_grad()
    def step(self, m):
        if m.get("reset_buf"):   # 새 지시 → LLM 시각 버퍼 비움 (원본 LMDrive visual_feature_buffer = [])
            self.state["buf"] = self.model.new_state(1, "cuda")["buf"]
            self.n_reset = getattr(self, "n_reset", 0) + 1
            if self.n_reset <= 5 or self.n_reset % 50 == 0: print(f"[server] buffer reset #{self.n_reset}", flush=True)
        run = (self.n % self.si == 0) or self.last is None
        self.n += 1
        if not run:
            return dict(self.last, fresh=False)
        f = enc.encode_batch(self.enc, self.preprocess(m), "cuda")
        risk = float(m.get("ttc", 1e9)) <= self.ttc_thr
        self.model.sel_near = bool(m.get("near", True)) if __import__("os").environ.get("VG_SEL_NEAR", "0") == "1" else None   # 셀렉터 오탐 차단
        mode = self.mode
        text = m["text"] + (' Caution: a pedestrian or vehicle may cut in ahead. Slow down and be ready to stop.' if (risk and self.risk_text) else "")
        if mode in ("dual", "navdual"):
            sp = torch.tensor([_spf(m)], device="cuda")
            nav = mode == "navdual" and re.search(r"lane|\b(left|right)\b", m["text"], re.I) is not None   # 내비 지시 구간
            m2mode = "learned" if mode == "navdual" else ("llm" if risk else "fast")
            thr2 = float(os.environ.get("VG_THR2", "0.5"))
            dl = False
            if mode == "navdual" and os.environ.get("VG_DEADLOCK", "0") == "1":   # navdual 교착 해제
                self._dl_n = getattr(self, "_dl_n", 0); self._dl_left = getattr(self, "_dl_left", 0)
                if self._dl_left > 0: dl = True; self._dl_left -= 1
                elif float(m["speed"]) < 0.2 and self.last is not None and self.last.get("theta", 0) > 0.5: self._dl_n += 1
                else: self._dl_n = 0
                if self._dl_n >= int(os.environ.get("VG_DL_STEPS", "100")):
                    self._dl_left = int(os.environ.get("VG_DL_FAST", "60")); self._dl_n = 0
                    print(f"[server] deadlock break at n={self.n}", flush=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.model.step(self.state, f, sp, [text], mode=("fast" if dl else "learned"), fixed_freq=self.freq, call_thr=self.thr, fuse=self.fuse)
                o2 = self.model2.step(self.state2, f, sp, [text], mode=((("llm" if float(o["call"][0]) > 0 else "learned") if not dl else "fast") if os.environ.get("VG_NAVMAX", "0") == "2" else m2mode), fixed_freq=self.freq, call_thr=thr2, fuse=self.fuse)
            use2 = (nav and not dl) if mode == "navdual" else risk
            if mode == "navdual" and os.environ.get("VG_NAVMAX", "0") == "1":   # 정규식 없이: 재현 게이트가 부르면 그쪽, 아니면 위험 게이트 (max 결합)
                use2 = (float(o2["call"][0]) > 0) and not dl; nav = use2
            if mode == "navdual" and os.environ.get("VG_NAVMAX", "0") == "2":   # 위험 게이트는 호출 여부만, LLM 경로는 항상 재현 모델
                use2 = True; nav = float(o2["call"][0]) > 0 and float(o["call"][0]) == 0
            if use2: o = dict(o, wp=o2["wp"], wp_fast=o2["wp_fast"], call=o2["call"], theta=o2["theta"], pi=o2["pi"])
            self.last = {"wp": o["wp"][0].float().cpu().numpy().tolist(), "wp_fast": o["wp_fast"][0].float().cpu().numpy().tolist(), "theta": float(o["call"][0]),
                         "p_call": float(o["theta"][0]), "learned": float(o["pi"][0]), "risk": bool(risk), "nav": bool(nav)}
            return self.last
        if mode in ("hybrid", "ttc"):
            # 학습 게이트 결정을 먼저 보고, 위험이면 강제 호출 (ttc 는 위험일 때만)
            base = "learned" if mode == "hybrid" else "fast"
            mode = "llm" if risk else base
        elif mode == "suppress":
            mode = "fast" if risk else "learned"
        if mode == "learned" and os.environ.get("VG_NAVPROTECT", "0") == "1" and re.search(r"lane", m["text"], re.I):
            mode = "llm"   # 차선 변경 지시 구간 호출 보장
        if mode == "learned" and os.environ.get("VG_DEADLOCK", "0") == "1":   # LLM 정지 교착 해제
            self._dl_n = getattr(self, "_dl_n", 0); self._dl_left = getattr(self, "_dl_left", 0)
            if self._dl_left > 0:
                mode = "fast"; self._dl_left -= 1
            elif float(m["speed"]) < 0.2 and self.last is not None and self.last.get("theta", 0) > 0.5:
                self._dl_n += 1
            else:
                self._dl_n = 0
            if self._dl_n >= int(os.environ.get("VG_DL_STEPS", "100")):
                self._dl_left = int(os.environ.get("VG_DL_FAST", "60")); self._dl_n = 0
                print(f"[server] deadlock break at n={self.n}", flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = self.model.step(self.state, f, torch.tensor([_spf(m)], device="cuda"), [text],
                                mode=mode, fixed_freq=self.freq, call_thr=self.thr, fuse=self.fuse)
        self.last = {"wp": o["wp"][0].float().cpu().numpy().tolist(), "wp_fast": o["wp_fast"][0].float().cpu().numpy().tolist(), "theta": float(o["call"][0]),
                     "p_call": float(o["theta"][0]), "learned": float(o["pi"][0]), "risk": bool(risk),
                     "brake_p": float(o["brake_p"][0]) if "brake_p" in o else 0.0,
                     "p_sel": float(o["p_sel"][0]) if "p_sel" in o else -1.0}
        return self.last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", default="learned", choices=["fast", "llm", "learned", "fixed", "hybrid", "ttc", "dual", "navdual", "suppress"])
    ap.add_argument("--freq", type=float, default=0.25, help="mode=fixed 의 호출 빈도 (논문 Fig.5b: 0.1/0.25/0.5)")
    ap.add_argument("--ttc-thr", type=float, default=3.0)
    ap.add_argument("--ckpt2", default=None, help="dual 모드: 위험 구간에서 쓸 두 번째 체크포인트")
    ap.add_argument("--risk-text", action="store_true", help="TTC 위험 시 지시문에 경고 문구 추가")
    ap.add_argument("--fuse", default="theta", choices=["theta","one","sqrt"], help="호출 시 융합 계수")
    ap.add_argument("--theta-thr", type=float, default=0.5, help="learned 호출 문턱 θ>thr. scripts/theta_threshold.py 로 목표 호출률에 맞춰 계산")
    ap.add_argument("--adapter-sel", default=None, help="선택기 npz (w,b). 호출 프레임에서 p_risk>thr 면 risk adapter")
    ap.add_argument("--sel-thr", type=float, default=0.5)
    ap.add_argument("--sel-mode", default="select", choices=["select","force","force1","lowthr"])
    ap.add_argument("--sel-call-thr", type=float, default=0.1)
    ap.add_argument("--adapter", default=None, choices=[None, "default", "risk"], help="adapter 고정")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ready-file", required=True)
    ap.add_argument("--config", default=None, help="(v1 호환용, 무시)")
    a = ap.parse_args()
    srv = Server(a)
    lis = Listener(("localhost", a.port), authkey=b"vlmgate")
    open(a.ready_file, "w").write(str(os.getpid()))
    print(f"[server] ready on {a.port}", flush=True)
    n, t0 = 0, time.time(); TM = {}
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
            ts = time.perf_counter()
            out = srv.step(m)
            try:
                import torch
                if torch.cuda.is_available(): torch.cuda.synchronize()
            except Exception: pass
            dt = (time.perf_counter() - ts) * 1000
            called = (float(out.get("theta", 0)) > 0) if isinstance(out, dict) else False
            TM.setdefault(called, []).append(dt)
            conn.send(out)
            n += 1
            if n % 500 == 0:
                f, c = TM.get(False, []), TM.get(True, [])
                mf = sum(f) / len(f) if f else float("nan"); mc = sum(c) / len(c) if c else float("nan")
                print(f"[server] {n} steps, wall {(time.time() - t0) / n * 1000:.0f} ms/step | model: no-call {mf:.1f} ms (n={len(f)}), call {mc:.1f} ms (n={len(c)}), call rate {len(c)/n*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()

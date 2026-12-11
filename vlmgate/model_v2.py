import os
"""AdaDrive (ICCV 2025) 재구현 v2 — 논문 3장 서술에 맞춘 버전.

v1(model.py)과 다른 점 (논문 근거)
  1. LS-Qformer 출력 f'_T = [Q^l ; Q^m_T]  (Eq. 10, 학습 토큰 20 + 메모리 토큰 20 = 40 토큰)
     - Q^m 만 다음 프레임으로 전파. LLM 출력은 메모리에 넣지 않는다 (v1 의 inject 제거).
     - 선택: Q-former 에 지시문 I_T 조건 (Eq. 9·10 의 I_T). 기본 off, 저자 확인 전까지 두 설정 모두 실험.
  2. Streaming Memory Buffer + PMF (3.4절, Eq. 11)
     - LLM 입력 버퍼는 최근 k 개 f'. 꽉 차면 밀려나는 프레임을 바로 뒤 프레임과 평균해 버퍼 맨 앞에 둔다.
     - f''_T = LLM(I_T, B'_T)  (Eq. 2). 프레임마다 버퍼가 달라서 LLM 을 프레임별로 호출한다.
  3. 학습 = 논문 원안 (3.2절)
     - 같은 프레임에서 W = P(f'), W_LLM = P(f' + f''), W_fuse = P(f' + θ·f'')  세 번 예측
     - L_ada = π(L_LLM + γ) + (1−π) L,  γ = max(d − (L − L_LLM), 0)  (Eq. 5–7)
     - warmup 동안 L_ada 없이 학습, 이후 켬 ("Following a warmup phase where both losses converge")
     - θ_T = softmax(MLP(f'_T))[CALL] (Eq. 3), π_T = Gumbel-Softmax (Eq. 4)
  4. Connector-H: 추론 시 LLM 을 부르면 P(f' + θ·f''), θ 는 연속값 (Eq. 8)
  5. 플래너: 4층 Transformer (~3M 파라미터, 4.1절). 웨이포인트 쿼리 5개가 f' 토큰에 cross-attention.

논문에 없는 선택 (가정, config 로 바꿀 수 있음)
  - L1 축약 방식 (mean / sum). d=0.3 의 스케일을 결정한다.
  - L_ada 안의 손실항은 detach (게이트만 L_ada 로 학습). 플래너·LLM 은 L, L_LLM, L_fuse 로 학습.
  - 총손실 가중치 (기본 전부 1).
  - 플래너 세부 (d_model 256, FFN 512, head 8 → 약 3.1M).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import SlowPath


class LSQformerV2(nn.Module):
    """Eq. 9–10. learnable Q^l(20) + memory Q^m(20). 출력 f' = [Q^l ; Q^m_T] (40 토큰), 다음 프레임에 Q^m_T 전달."""
    def __init__(self, in_dim=256, dim=256, n_query=20, n_memory=20, layers=2, heads=8, text_dim=None):
        super().__init__()
        self.n_q, self.n_m, self.dim = n_query, n_memory, dim
        self.in_proj = nn.Linear(in_dim, dim)
        self.text_proj = nn.Linear(text_dim, dim) if text_dim else None
        self.query = nn.Parameter(torch.randn(1, n_query, dim) * 0.02)
        self.memory0 = nn.Parameter(torch.randn(1, n_memory, dim) * 0.02)
        self.type_emb = nn.Parameter(torch.zeros(1, 2, dim))
        self.cross = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.self_attn = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True)
                                        for _ in range(layers)])
        self.norm_x = nn.LayerNorm(dim)
        self.norm_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])

    def init_memory(self, bs):
        return self.memory0.expand(bs, -1, -1)

    def forward(self, feats, memory, text_emb=None, text_mask=None):
        """feats (B,106,in), memory (B,n_m,D), text_emb (B,Lt,text_dim) 선택 → f' (B,n_q+n_m,D), new memory (B,n_m,D)"""
        x = self.norm_x(self.in_proj(feats))
        kpm = None
        if self.text_proj is not None and text_emb is not None:
            x = torch.cat([x, self.text_proj(text_emb.float())], 1)
            if text_mask is not None:
                kpm = torch.cat([torch.zeros(x.size(0), feats.size(1), dtype=torch.bool, device=x.device), ~text_mask.bool()], 1)
        q = torch.cat([self.query.expand(feats.size(0), -1, -1) + self.type_emb[:, 0:1],
                       memory + self.type_emb[:, 1:2]], 1)
        for ca, sa, ln in zip(self.cross, self.self_attn, self.norm_q):
            q = q + ca(ln(q), x, x, key_padding_mask=kpm, need_weights=False)[0]
            q = sa(q)
        return q, q[:, self.n_q:]


class TransformerPlanner(nn.Module):
    """4층 Transformer 플래너 (4.1절 'The planner adopts a 4-layer Transformer'). 현재 프레임 f' 만 본다 (3.2절)."""
    def __init__(self, dim=256, layers=4, heads=8, ff=512, n_wp=5, max_tokens=64):
        super().__init__()
        self.n_wp = n_wp
        self.wp_query = nn.Parameter(torch.randn(1, n_wp, dim) * 0.02)
        self.speed_fc = nn.Linear(1, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, dim))
        layer = nn.TransformerDecoderLayer(dim, heads, ff, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

    def forward(self, tokens, speed):
        """tokens (B,N,D), speed (B,) → 웨이포인트 (B,5,2) (자차 좌표, 누적 아님)"""
        mem = torch.cat([tokens, self.speed_fc(speed.float()[:, None, None].to(tokens.dtype))], 1)
        mem = mem + self.pos[:, :mem.size(1)].to(mem.dtype)
        q = self.wp_query.expand(tokens.size(0), -1, -1).to(mem.dtype)
        return self.head(self.norm(self.dec(q, mem)))


class GRUPlanner(nn.Module):
    """v1 과 같은 GRU 디코더 (비교용)."""
    def __init__(self, dim=256, hidden=256, n_wp=5):
        super().__init__()
        self.n_wp = n_wp
        self.pool = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.speed_fc = nn.Linear(1, hidden)
        self.gru = nn.GRUCell(2, hidden)
        self.out = nn.Linear(hidden, 2)

    def forward(self, tokens, speed):
        with torch.autocast("cuda", enabled=False):
            tokens, speed = tokens.float(), speed.float()
            z = self.pool(tokens.mean(1)) + self.speed_fc(speed[:, None])
            x = torch.zeros(tokens.size(0), 2, device=tokens.device)
            wps = []
            for _ in range(self.n_wp):
                z = self.gru(x, z)
                x = x + self.out(z)
                wps.append(x)
            return torch.stack(wps, 1)


class ConnectorW(nn.Module):
    """Eq. 3: θ_T = MLP(f'_T) → 2 클래스 (SKIP, CALL) 로짓. θ = softmax[CALL]."""
    def __init__(self, dim=256, hidden=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, fprime):
        return self.mlp(fprime.mean(1))


class ORGate(nn.Module):
    """단일 게이트 공동 학습용: 헤드1(고정) OR 헤드2(학습). 출력 = log[1-p_or, p_or], p_or = 1-(1-p1)(1-p2)."""
    def __init__(self, h1, h2):
        super().__init__(); self.head1, self.head2 = h1, h2
    def forward(self, x, *a, **k):
        with torch.no_grad():
            l1 = self.head1(x, *a, **k)
        l2 = self.head2(x, *a, **k)
        p1 = l1.float().softmax(-1)[..., 1]; p2 = l2.float().softmax(-1)[..., 1]
        p = (1 - (1 - p1) * (1 - p2)).clamp(1e-6, 1 - 1e-6)
        return torch.stack([torch.log1p(-p), torch.log(p)], -1).to(l2.dtype)

class PMFBuffer:
    """Streaming Memory Buffer (3.4절). 용량 k. pmf=False 면 FIFO (Fig. 5a 비교용).
    Eq. 11: 꽉 찬 상태에서 새 프레임이 들어오면 맨 앞(밀려날) 프레임을 그다음 프레임과 평균해 맨 앞에 둔다."""
    def __init__(self, k, pmf=True):
        self.k, self.pmf, self.buf = k, pmf, []

    def push(self, f):
        self.buf.append(f)
        if len(self.buf) > self.k:
            old = self.buf.pop(0)
            if self.pmf:
                self.buf[0] = (old + self.buf[0]) / 2

    def stack(self):
        return torch.stack(self.buf, 1)       # (B,n,N,D)


def l1(W, gt, reduction):
    e = (W.float() - gt.float()).abs()
    return e.sum((1, 2)) if reduction == "sum" else e.mean((1, 2))


class AdaDriveV2(nn.Module):
    def __init__(self, cfg, tiny_test=False):
        super().__init__()
        m, g, d = cfg["model"], cfg["gate"], cfg["data"]
        D = m["qformer_dim"]
        self.cfg = cfg
        self.k = m.get("buffer_k", 10)
        self.pmf = m.get("pmf", True)
        self.llm_frames = m.get("llm_frames", 4)
        self.reduction = g.get("l1_reduction", "mean")
        llm_dtype = getattr(torch, m["llm_dtype"]) if torch.cuda.is_available() else torch.float32
        self.slow = SlowPath(cfg["paths"]["llm_name"], D, m["n_query"] + m["n_memory"], m["llm_lora"], m["lora_r"],
                             m["lora_alpha"], m["lora_dropout"], llm_dtype, tiny_test=tiny_test, risk_adapter=m.get("risk_adapter", False))
        self.sel_w, self.sel_b, self.sel_thr = None, 0.0, 0.5
        self.sel_mode, self.sel_call_thr = "select", 0.1   # select: adapter 만 선택 / force: 강제 호출 / lowthr: 문턱 완화   # adapter 선택기 (f' 평균 → p_risk), 서버에서 로드
        text_dim = self.slow.h if m.get("qformer_text", False) else None
        self.qformer = LSQformerV2(d["feat_dim"], D, m["n_query"], m["n_memory"], m["qformer_layers"], m["qformer_heads"],
                                   text_dim=text_dim)
        if m.get("planner", "transformer") == "transformer":
            self.planner = TransformerPlanner(D, m.get("planner_layers", 4), m.get("planner_heads", 8),
                                              m.get("planner_ff", 512), m["n_waypoints"])
        else:
            self.planner = GRUPlanner(D, m.get("planner_hidden", 256), m["n_waypoints"])
        self.gate = ConnectorW(D)
        if m.get("or_gate", False):
            self.gate = ORGate(ConnectorW(D), ConnectorW(D))
        self.gate_txt = None
        if m.get("gate_text", False):   # 지시문 조건부 게이트: 단어 임베딩 평균 → 선형층 → f' 에 더함 (0 초기화 = 원래 게이트와 동일하게 시작)
            _E = self.slow.llm.get_input_embeddings().embedding_dim; _gt = str(m.get("gate_text"))
            if _gt == "flag":
                self.gate_txt = nn.Embedding(2, D); nn.init.zeros_(self.gate_txt.weight)
            elif _gt == "mlp":
                self.gate_txt = nn.Sequential(nn.LayerNorm(_E), nn.Linear(_E, D), nn.GELU(), nn.Linear(D, D))
                nn.init.zeros_(self.gate_txt[-1].weight); nn.init.zeros_(self.gate_txt[-1].bias)
            else:
                self.gate_txt = nn.Linear(_E, D); nn.init.zeros_(self.gate_txt.weight); nn.init.zeros_(self.gate_txt.bias)
        self.brake_head = nn.Linear(D, 1) if m.get("brake_head", False) else None
        self.tau, self.margin_d = g["gumbel_tau"], g["margin_d"]

    def set_tau(self, tau):
        self.tau = tau

    def _text(self, texts, device):
        if not isinstance(self.qformer.text_proj, nn.Module):
            return None, None
        with torch.no_grad():
            return self.slow.embed_text(texts, device)

    def _gate_bias(self, texts, device):
        if getattr(self, "gate_txt", None) is None: return None
        p0 = next(self.gate_txt.parameters())
        if isinstance(self.gate_txt, nn.Embedding):
            import re as _re
            idx = torch.tensor([1 if _re.search(r"lane|\b(left|right)\b", str(t), _re.I) else 0 for t in texts], device=p0.device)
            return self.gate_txt(idx)[:, None, :]
        with torch.no_grad():
            e, mk = self.slow.embed_text(texts, device)
            mk = torch.ones_like(e[..., :1]) if mk is None else mk.to(e.dtype).unsqueeze(-1)
            pooled = (e * mk).sum(1) / mk.sum(1).clamp_min(1)
        return self.gate_txt(pooled.to(p0.dtype))[:, None, :]

    def _llm(self, buffers, texts):
        """buffers: list of (B,n,N,D) (프레임별 버퍼) → f'' (B,len,N,D). 같은 길이끼리 묶어 한 번에 호출."""
        out = [None] * len(buffers)
        by_len = {}
        for i, b in enumerate(buffers):
            by_len.setdefault(b.size(1), []).append(i)
        for n, idx in by_len.items():
            x = torch.cat([buffers[i] for i in idx], 0)                       # (B*len, n, N, D)
            tx = texts * len(idx)
            fpp = self.slow(x, tx)[:, -1]                                      # 버퍼 마지막(현재) 프레임 위치 출력
            for j, i in enumerate(idx):
                out[i] = fpp[j * len(texts):(j + 1) * len(texts)]
        return torch.stack(out, 1)

    def gate_theta(self, logits, mode, train_sample):
        """θ (연속, Connector-H 계수) 와 π (이진 호출). mode: learned / fast / llm / fixed_* 는 바깥에서 π 지정."""
        theta = F.softmax(logits.float(), -1)[:, 1]
        if train_sample:
            pi = F.gumbel_softmax(logits.float(), tau=self.tau, hard=True)[:, 1]
        else:
            pi = (theta > 0.5).float()
        return theta, pi

    def forward(self, batch, gate_on=True):
        """학습/평가용. batch: feats (B,L,106,256), wp (B,L,5,2), speed (B,L), text [B]
        LS-Qformer 는 L 프레임 전체를 흘려 메모리를 만들고, LLM·손실은 마지막 llm_frames 프레임에서만 계산 (비용 제한).
        반환: 프레임별 (B,M) L, L_llm, L_fuse, theta, pi, logits, delta(=L−L_llm)."""
        feats, wp, speed, texts = batch["feats"], batch["wp"], batch["speed"], batch["text"]
        B, L = feats.shape[:2]
        M = min(self.llm_frames, L)
        temb, tmask = self._text(texts, feats.device)
        mem = self.qformer.init_memory(B)
        buf = PMFBuffer(self.k, self.pmf)
        fps, bufs = [], []
        for t in range(L):
            fp, mem = self.qformer(feats[:, t], mem, temb, tmask)
            buf.push(fp)
            if t >= L - M:
                fps.append(fp); bufs.append(buf.stack())
        fpp = self._llm(bufs, texts)                                           # (B,M,N,D)
        gb = self._gate_bias(texts, feats.device)
        res = {k: [] for k in ("L", "L_llm", "L_fuse", "theta", "pi", "logits")}
        for j in range(M):
            t = L - M + j
            fp, gt, sp = fps[j], wp[:, t], speed[:, t]
            _pd = float(os.environ.get("VG_SPEED_DROP", "0"))
            if self.training and _pd > 0:
                _m = torch.rand_like(sp.float()) < _pd
                sp = torch.where(_m, torch.rand_like(sp.float()) * 8.0, sp.float()).to(sp.dtype)
            gt_l = gt                                                          # LLM/융합 경로 목표: 위험 프레임은 ego 쪽으로 축소 (보수적 목표)
            _rt = float(os.environ.get("VG_RISK_TARGET", "1"))
            if _rt < 1.0 and "risk_cls" in batch:
                _r = (batch["risk_cls"][:, t] > 0).to(gt.dtype)[:, None, None]
                P = torch.cat([torch.zeros_like(gt[:, :1]), gt], 1)                      # (B,6,2) ego 원점 + 5점
                seg = (P[:, 1:] - P[:, :-1]).norm(dim=-1).clamp_min(1e-6)                 # (B,5)
                cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)          # (B,6)
                pts = []
                for i in range(1, 6):                                                      # 같은 경로선 위, 호길이 α배 지점
                    ti = _rt * cum[:, i]
                    idx = ((cum[:, :-1] <= ti[:, None]).sum(1) - 1).clamp(0, 4)
                    fr = ((ti - cum.gather(1, idx[:, None])[:, 0]) / seg.gather(1, idx[:, None])[:, 0]).clamp(0, 1)
                    p0 = P.gather(1, idx[:, None, None].expand(-1, 1, 2))[:, 0]; p1 = P.gather(1, (idx + 1)[:, None, None].expand(-1, 1, 2))[:, 0]
                    pts.append(p0 + fr[:, None] * (p1 - p0))
                gt_s = torch.stack(pts, 1)
                gt_l = gt * (1 - _r) + gt_s * _r
            logits = self.gate(fp if gb is None else fp + gb.to(fp.dtype))
            theta, pi = self.gate_theta(logits, "learned", self.training)
            if getattr(self, "gate_teacher", None) is not None:
                with torch.no_grad():
                    tth, _ = self.gate_theta(self.gate_teacher(fp), "learned", False)
                res.setdefault("theta_t", []).append(tth.detach())
            W = self.planner(fp, sp)
            W_llm = self.planner(fp + fpp[:, j], sp)
            W_fuse = self.planner(fp + theta[:, None, None].to(fp.dtype) * fpp[:, j], sp)
            res["L"].append(l1(W, gt, self.reduction)); res["L_llm"].append(l1(W_llm, gt_l, self.reduction))
            if self.brake_head is not None: res.setdefault("brake_logit", []).append(self.brake_head((fp + fpp[:, j]).mean(1)).squeeze(-1))
            res["L_fuse"].append(l1(W_fuse, gt_l, self.reduction))
            res["theta"].append(theta); res["pi"].append(pi); res["logits"].append(logits)
        out = {k: torch.stack(v, 1) for k, v in res.items()}
        out["delta"] = out["L"] - out["L_llm"]
        if "brake" in batch: out["brake_gt"] = batch["brake"][:, L - M:]
        if "risk_cls" in batch:
            out["risk"] = (batch["risk_cls"][:, L - M:] > 0).float()        # (B,M) 위험 프레임
        if "nav" in batch:
            out["nav"] = batch["nav"].float().view(-1, 1).expand(-1, M)      # (B,M) 지시 구간 (lane/left/right)
        return out

    # ---------- 스트리밍 추론 (closed-loop / 순차 평가) ----------
    def new_state(self, bs, device):
        return dict(mem=self.qformer.init_memory(bs).to(device), buf=PMFBuffer(self.k, self.pmf), t=0)

    @torch.no_grad()
    def step(self, state, feat, speed, texts, mode="learned", fixed_freq=None, call_thr=0.5, fuse="theta"):
        """한 프레임 (B,106,256). mode: learned / fast / llm / fixed (fixed_freq 간격) → dict(wp, theta, pi, call)
        LLM 은 호출할 때만 실행 (논문의 효율 구조 그대로). 버퍼는 매 프레임 갱신."""
        temb, tmask = self._text(texts, feat.device)
        fp, state["mem"] = self.qformer(feat, state["mem"], temb, tmask)
        state["buf"].push(fp)
        _gb = self._gate_bias(texts, feat.device)
        theta, pi = self.gate_theta(self.gate(fp if _gb is None else fp + _gb.to(fp.dtype)), "learned", False)
        if mode == "fast":
            call = torch.zeros_like(pi)
        elif mode == "llm":
            call = torch.ones_like(pi)
        elif mode == "fixed":
            every = max(1, int(round(1.0 / max(fixed_freq, 1e-6))))
            call = torch.full_like(pi, 1.0 if state["t"] % every == 0 else 0.0)
        else:
            call = (theta > call_thr).float()   # call_thr=0.5 이면 원래 π 와 같음. 낮추면 호출률↑ (heldout θ 분위수로 보정)
        # Connector-H: 논문 원안(learned, 문턱 0.5)은 θ 배. 문턱을 보정(≠0.5)하면 θ 가 0.00x 라 θ 배는 사실상 0 → 전량(1) 반영.
        # 기준선(fast/llm/fixed)은 전량 반영.
        coef = theta if (mode == "learned" and (call_thr == 0.5 or __import__("os").environ.get("VG_FUSE_THETA") == "1")) else torch.ones_like(theta)
        if mode == "llm" and os.environ.get("VG_LLM_THETA") == "1": coef = theta.clamp(min=0.05)   # 항상 호출 + θ 가중 합성
        if mode == "llm" and os.environ.get("VG_LLM_THETA") == "1": coef = theta.clamp(min=0.05)   # 항상 호출 + θ 가중 합성
        if fuse == "one": coef = torch.ones_like(theta)
        elif fuse == "sqrt": coef = theta.clamp(min=0).sqrt()
        _g2 = os.environ.get("VG_GATE2")
        if _g2 and mode == "learned":   # 단일 게이트 헤드 2개: 헤드1=주행 필요(재현 게이트), 헤드2=위험(G3 게이트), OR 결합
            if getattr(self, "gate2", None) is None:
                import copy
                sd = torch.load(_g2, map_location="cpu")["model"]
                g2 = {k[5:]: v for k, v in sd.items() if k.startswith("gate.")}
                self.gate2 = copy.deepcopy(self.gate); self.gate2.load_state_dict(g2); self.gate2.to(fp.device).eval()
                self.thr2 = float(os.environ.get("VG_GATE2_THR", "0.458726"))
                print(f"[gate2] loaded {len(g2)} tensors from {_g2}, thr2 {self.thr2}", flush=True)
            th2, _ = self.gate_theta(self.gate2(fp), "learned", False)
            c2 = (th2 > self.thr2).float(); risk_only = c2 * (1 - call)
            call = torch.maximum(call, c2); coef = torch.where(risk_only > 0, torch.ones_like(coef), coef)
        _fm = os.environ.get("VG_FUSE_MULT")
        if _fm: coef = coef * float(_fm)
        W = self.planner(fp, speed)
        p_sel = None
        if self.sel_w is not None:          # 호출된 프레임에서만 adapter 선택
            _v = fp.float().mean(1); _logit = _v @ self.sel_w + self.sel_b
            if not hasattr(self, "_dbg_n"): self._dbg_n = 0
            if self._dbg_n < 5: self._dbg_n += 1; print(f"[sel] fp.mean(1): mean {_v.mean().item():.4f} std {_v.std().item():.4f} absmax {_v.abs().max().item():.2f} | logit {_logit[0].item():.2f}", flush=True)
            p_sel = torch.sigmoid(_logit)
            is_risk = float(p_sel[0]) > self.sel_thr and (getattr(self, "sel_near", None) is not False)
            self.slow.use_adapter("risk" if is_risk else "default")
            # 강제 호출 타임아웃: VG_FORCE_MAX 스텝 연속 강제 후 VG_FORCE_COOL 스텝 동안 해제 (0 = 끔)
            _fmax = int(__import__("os").environ.get("VG_FORCE_MAX", "0")); _fcool = int(__import__("os").environ.get("VG_FORCE_COOL", "100"))
            _forced = True
            if _fmax > 0:
                if state.get("force_cool", 0) > 0: state["force_cool"] -= 1; _forced = False
                elif is_risk:
                    state["force_run"] = state.get("force_run", 0) + 1
                    if state["force_run"] >= _fmax: state["force_run"] = 0; state["force_cool"] = _fcool
                else: state["force_run"] = 0
            if is_risk and mode == "learned" and _forced:               # 선택기가 호출에도 관여
                if self.sel_mode == "force": call = torch.ones_like(pi)
                elif self.sel_mode == "lowthr": call = (theta > self.sel_call_thr).float()
                elif self.sel_mode == "force1": call = torch.ones_like(pi); coef = torch.ones_like(coef)   # 위험 강제 호출 + 융합 계수 1
        W_fast = W
        if call.any():
            fpp = self.slow(state["buf"].stack(), texts)[:, -1]
            if not hasattr(self, "_pl_init"):
                self._pl_init = True; _p = os.environ.get("VG_PLANNER_LLM")
                if _p:
                    import copy
                    self.planner_llm = copy.deepcopy(self.planner)
                    _sd = torch.load(_p, map_location="cpu"); _sd = _sd.get("model", _sd)
                    _sub = {k[len("planner."):]: v for k, v in _sd.items() if k.startswith("planner.")}
                    _m, _u = self.planner_llm.load_state_dict(_sub, strict=False)
                    print(f"[planner_llm] {_p}: {len(_sub)} tensors, missing {len(_m)} unexpected {len(_u)}", flush=True)
            _pl = getattr(self, "planner_llm", None) or self.planner
            W_call = _pl(fp + coef[:, None, None].to(fp.dtype) * fpp, speed)
            W = torch.where(call[:, None, None].bool(), W_call, W)
            if self.brake_head is not None:
                bp = torch.sigmoid(self.brake_head((fp + fpp).mean(1)).squeeze(-1))
                brake_p = torch.where(call.bool(), bp, torch.zeros_like(bp))
        state["t"] += 1
        out = dict(wp=W, wp_fast=W_fast, theta=theta, pi=pi, call=call)
        if p_sel is not None: out["p_sel"] = p_sel
        if self.brake_head is not None: out["brake_p"] = brake_p if call.any() else torch.zeros_like(theta)
        return out


def loss_v2(out, cfg, gate_on):
    """총손실 = w_fast·L + w_llm·L_LLM + w_fuse·L_fuse + λ_ada·L_ada (warmup 뒤).
    L_ada (Eq. 6) 의 손실항은 detach → 게이트 π 만 이 항으로 학습. θ 는 L_fuse 로도 학습 (Connector-H, 3.2절)."""
    g = cfg["gate"]
    w = g.get("loss_weights", {"fast": 1.0, "llm": 1.0, "fuse": 1.0})
    # [우리 확장 2] 위험 가중 LLM 손실: 위험 프레임에서 LLM·융합 경로 오차를 (1+w)배 → LLM 이 위험 상황을 집중 학습
    rw = g.get("llm_risk_w", 0.0)
    wr = (1.0 + rw * out["risk"]) if (rw > 0 and "risk" in out) else torch.ones_like(out["L_llm"])
    if "brake_logit" in out and "brake_gt" in out:
        bw = 1.0 + 2.0 * out.get("risk", torch.zeros_like(out["brake_gt"]))
        L_brake = (bw * torch.nn.functional.binary_cross_entropy_with_logits(out["brake_logit"].float(), out["brake_gt"].float(), reduction="none")).sum() / bw.sum()
    else: L_brake = None
    Lt = w["fast"] * out["L"].mean() + w["llm"] * (wr * out["L_llm"]).sum() / wr.sum() * 1.0 + w["fuse"] * (wr * out["L_fuse"]).sum() / wr.sum()
    if L_brake is not None: Lt = Lt + g.get("brake_w", 1.0) * L_brake
    La = torch.zeros((), device=Lt.device)
    if gate_on:
        Lf, Ll, pi = out["L"].detach(), out["L_llm"].detach(), out["pi"]
        # 위험 항 (우리 확장, 논문에 없음): 위험 프레임에서 안 부르면 벌점 γ_risk → 부르는 쪽이 이득이 되게
        g_risk = g.get("gamma_risk", 0.0)
        skip_pen = g_risk * out["risk"] if (g_risk > 0 and "risk" in out) else torch.zeros_like(Lf)
        La_vec = pi * (Ll + F.relu(g["margin_d"] - (Lf - Ll))) + (1 - pi) * (Lf + skip_pen)
        dist = g.get("distill_w", 0.0) > 0 and "theta_t" in out and "nav" in out
        oth = (1 - out["nav"]) if dist else torch.ones_like(La_vec)
        La = (La_vec * oth).sum() / oth.sum().clamp_min(1)
        if dist:
            nav = out["nav"]; th = out["theta"].float().clamp(1e-6, 1 - 1e-6); tt = out["theta_t"].float()
            Ld = -(tt * th.log() + (1 - tt) * (1 - th).log())
            La = La + g["distill_w"] * (Ld * nav).sum() / nav.sum().clamp_min(1)
        # 호출 예산 항 (우리 확장): 배치 평균 호출률을 budget 에 묶음 → gamma_risk 가 전체 호출률을 밀어올리지 않게
        if g.get("budget_w", 0.0) > 0:
            if dist:
                La = La + g["budget_w"] * ((pi * oth).sum() / oth.sum().clamp_min(1) - g.get("budget", 0.25)) ** 2
            elif "nav" in out and g.get("budget_nav") is not None:
                # 구간별 예산 (단일 게이트용): 지시 구간/비지시 구간 평균 호출률을 각각 재현 게이트 값에 묶음
                for m, B in ((out["nav"], g["budget_nav"]), (1 - out["nav"], g.get("budget_other", g.get("budget", 0.25)))):
                    if m.sum() > 0: La = La + g["budget_w"] * ((pi * m).sum() / m.sum() - B) ** 2
            else:
                La = La + g["budget_w"] * (pi.mean() - g.get("budget", 0.25)) ** 2
        # 양극화 항 (우리 확장): θ 이진 엔트로피 벌점 → θ>0.5 하나로 호출이 갈리게 (임계값 보정·α=1 불필요)
        if g.get("ent_w", 0.0) > 0:
            th = out["theta"].float().clamp(1e-6, 1 - 1e-6)
            La = La + g["ent_w"] * (-(th * th.log() + (1 - th) * (1 - th).log())).mean()
    total = Lt + g.get("lambda_ada", 1.0) * La
    with torch.no_grad():
        stats = dict(L=out["L"].mean().item(), L_llm=out["L_llm"].mean().item(), L_fuse=out["L_fuse"].mean().item(),
                     L_ada=La.item(), call=out["pi"].mean().item(), theta=out["theta"].mean().item(), call05=(out["theta"] > 0.5).float().mean().item(),
                     call_risk=(out["pi"] * out["risk"]).sum().item() / max(out["risk"].sum().item(), 1) if "risk" in out else 0.0,
                     risk_frac=out["risk"].mean().item() if "risk" in out else 0.0,
                     call_nav=(out["pi"] * out["nav"]).sum().item() / max(out["nav"].sum().item(), 1) if "nav" in out else 0.0,
                     delta=out["delta"].mean().item(), harm=(out["delta"] < 0).float().mean().item(),
                     delta_risk=(out["delta"] * out["risk"]).sum().item() / max(out["risk"].sum().item(), 1) if "risk" in out else 0.0)
    return total, stats

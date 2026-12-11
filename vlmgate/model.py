"""AdaDrive-inspired gate.

frozen encoder tokens f_T (106×256)
  → LS-Qformer (learnable 20 + memory 20 쿼리, 이전 프레임 memory 전파)      → f'_T (20×D)
  → fast planner P(f'_T)                                                   → W_fast
  → slow path: TinyLlama(LoRA) over [지시문 텍스트 + k 프레임 f' 토큰] (causal) → f''_T (20×D)
  → Connector-W: θ_T = MLP(mean f'_T) → Gumbel-Softmax → π_T ∈ {CALL, SKIP}
  → Connector-H: W_T = P(f'_T + θ_T·f''_T)   (별도 파라미터 없음, θ 재사용)
  → PMF: memory_{T+1} += θ_T · inject(f''_T)  (LLM 출력을 다음 프레임 memory 로 전파)

mode: 'learned' (게이트 결정), 'fast' (θ≡0, LLM 0 %), 'llm' (θ≡1, LLM 100 %).
학습·평가 모두 LLM 은 항상 실행해서 Δ_T = L_fast − L_llm 을 프레임마다 얻는다.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LSQformer(nn.Module):
    def __init__(self, in_dim=256, dim=256, n_query=20, n_memory=20, layers=2, heads=8):
        super().__init__()
        self.n_q, self.n_m, self.dim = n_query, n_memory, dim
        self.in_proj = nn.Linear(in_dim, dim)
        self.query = nn.Parameter(torch.randn(1, n_query, dim) * 0.02)
        self.memory0 = nn.Parameter(torch.randn(1, n_memory, dim) * 0.02)
        self.type_emb = nn.Parameter(torch.zeros(1, 2, dim))  # 0 learnable / 1 memory
        self.cross = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.self_attn = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True)
                                        for _ in range(layers)])
        self.norm_x = nn.LayerNorm(dim)
        self.norm_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])

    def init_memory(self, bs):
        return self.memory0.expand(bs, -1, -1)

    def forward(self, feats, memory):
        """feats (B,106,in_dim), memory (B,n_m,dim) → f' (B,n_q,dim), new memory (B,n_m,dim)"""
        x = self.norm_x(self.in_proj(feats))
        q = torch.cat([self.query.expand(feats.size(0), -1, -1) + self.type_emb[:, 0:1],
                       memory + self.type_emb[:, 1:2]], 1)
        for ca, sa, ln in zip(self.cross, self.self_attn, self.norm_q):
            q = q + ca(ln(q), x, x, need_weights=False)[0]
            q = sa(q)
        return q[:, :self.n_q], q[:, self.n_q:]


class WaypointPlanner(nn.Module):
    """LMDrive 의 GRU 웨이포인트 디코더와 같은 형태: 누적 Δ 예측 5 스텝."""
    def __init__(self, dim=256, hidden=256, n_wp=5, use_target_point=False):
        super().__init__()
        self.n_wp, self.use_tp = n_wp, use_target_point
        self.pool = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.speed_fc = nn.Linear(1, hidden)
        self.gru = nn.GRUCell(4, hidden)
        self.out = nn.Linear(hidden, 2)

    def forward(self, tokens, tp, speed):
        # GRUCell 의 CUDA 커널이 bf16 을 지원하지 않는다 → 플래너는 fp32 로 (autocast 끔). 작은 모듈이라 비용 무시 가능.
        with torch.autocast("cuda", enabled=False):
            tokens, tp, speed = tokens.float(), tp.float(), speed.float()
            if not self.use_tp:
                # LMDrive/AdaDrive 와 동일: 플래너는 경로 목표점을 받지 않는다. 경로 정보는 지시문 → LLM 경로로만 들어온다.
                # (목표점을 주면 fast 플래너가 이미 갈 곳을 알아 Δ≈0 이 되고 게이트가 붕괴한다 — 2026-09-26 확인)
                tp = torch.zeros_like(tp)
            z = self.pool(tokens.mean(1)) + self.speed_fc(speed[:, None])
            x = torch.zeros(tokens.size(0), 2, device=tokens.device, dtype=z.dtype)
            wps = []
            for _ in range(self.n_wp):
                z = self.gru(torch.cat([x, tp], 1), z)
                x = x + self.out(z)
                wps.append(x)
            return torch.stack(wps, 1)  # (B,5,2)


class SlowPath(nn.Module):
    """TinyLlama(LoRA) — 텍스트 지시문 + k 프레임의 f' 토큰 → 프레임별 f''."""
    def __init__(self, llm_name, dim=256, n_q=20, lora=True, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                 dtype=torch.bfloat16, tiny_test=False, risk_channel=False, risk_adapter=False):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
        if tiny_test:  # 합성 테스트용 초소형 LLaMA (다운로드 없음)
            cfg = LlamaConfig(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)
            self.llm = LlamaForCausalLM(cfg).to(dtype)
            self.tok = None
        else:
            self.tok = AutoTokenizer.from_pretrained(llm_name, use_fast=False)
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.llm = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype=dtype, low_cpu_mem_usage=True)
        self.llm.config.use_cache = False
        for p in self.llm.parameters():
            p.requires_grad_(False)
        if lora:
            from peft import LoraConfig, get_peft_model
            self.llm = get_peft_model(self.llm, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                                           bias="none", task_type="CAUSAL_LM"))
            if risk_adapter:   # 위험 전용 두 번째 adapter (주행 adapter 'default' 와 분리)
                self.llm.add_adapter("risk", LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                                        bias="none", task_type="CAUSAL_LM"))
                self.llm.set_adapter("default")
        else:
            for p in self.llm.parameters():
                p.requires_grad_(True)
        self.risk_adapter = bool(lora and risk_adapter)
        h = self.llm.config.hidden_size
        self.n_q, self.h, self.dtype = n_q, h, dtype
        self.to_llm = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, h))
        self.from_llm = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, dim))
        self.frame_sep = nn.Parameter(torch.randn(1, 1, h) * 0.02)   # 프레임 경계 토큰
        self.frame_pos = nn.Parameter(torch.zeros(1, 64, 1, h))       # 프레임 순서 임베딩 (k ≤ 64)
        self.risk_emb = nn.Embedding(3, h) if risk_channel else None  # 위험 채널 실험: 프레임별 위험 클래스를 sep 토큰에 더함
        if risk_channel:
            nn.init.zeros_(self.risk_emb.weight)

    def use_adapter(self, name):
        if self.risk_adapter: self.llm.base_model.set_adapter(["default", "risk"] if name == "risk" else ["default"])   # risk = 주행 위에 위험 adapter 를 얹음

    def embed_text(self, texts, device):
        if self.tok is None:
            ids = torch.randint(0, 1000, (len(texts), 8), device=device)
            att = torch.ones_like(ids)
        else:
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            ids, att = enc.input_ids, enc.attention_mask
        return self.llm.get_input_embeddings()(ids), att

    def forward(self, fprime, texts, nav_cls=None, risk_cls=None):
        """fprime (B,k,n_q,dim) → f'' (B,k,n_q,dim)  (nav_cls 는 오라클 호환용, 무시; risk_cls (B,k) 는 위험 채널 켰을 때만)"""
        B, k, n, d = fprime.shape
        device = fprime.device
        txt, txt_att = self.embed_text(texts, device)                             # (B,Lt,h)
        vis = self.to_llm(fprime).to(txt.dtype) + self.frame_pos[:, :k].to(txt.dtype)  # (B,k,n,h)
        sep = self.frame_sep.to(txt.dtype).expand(B, k, 1, -1)
        if self.risk_emb is not None and risk_cls is not None:
            sep = sep + self.risk_emb(risk_cls.to(device))[:, :, None, :].to(txt.dtype)
        vis = torch.cat([sep, vis], 2).reshape(B, k * (n + 1), -1)                 # 프레임마다 [sep, n 토큰]
        emb = torch.cat([txt, vis], 1)
        att = torch.cat([txt_att, torch.ones(B, vis.size(1), dtype=txt_att.dtype, device=device)], 1)
        out = self.llm(inputs_embeds=emb, attention_mask=att, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states[-1][:, txt.size(1):]                                # (B,k*(n+1),h)
        hs = hs.reshape(B, k, n + 1, -1)[:, :, 1:]                                 # sep 제외
        return self.from_llm(hs.float())                                           # (B,k,n,dim)


class OracleSlow(nn.Module):
    """대조 실험용: LLM 대신 지시문 클래스 임베딩을 f'' 로 준다 (텍스트 접지의 상한선). 학습 파라미터 = 임베딩 + 쿼리별 오프셋."""
    def __init__(self, dim=256, n_q=20, n_cls=7, risk_channel=False):
        super().__init__()
        self.emb = nn.Embedding(n_cls, dim)
        self.risk_emb = nn.Embedding(3, dim) if risk_channel else None
        self.q_off = nn.Parameter(torch.zeros(1, n_q, dim))
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, fprime, texts, nav_cls=None, risk_cls=None):
        B, k, n, d = fprime.shape
        e = self.emb(nav_cls.to(fprime.device))[:, None, None, :].expand(B, k, n, d)   # (B,k,n,d)
        if self.risk_emb is not None and risk_cls is not None:
            e = e + self.risk_emb(risk_cls.to(fprime.device))[:, :, None, :]           # 프레임별 위험 클래스
        return self.proj(e + self.q_off[None])


class ConnectorW(nn.Module):
    """θ_T = MLP(mean f'_T) → 2-logit (SKIP, CALL)."""
    def __init__(self, dim=256, hidden=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, fprime):
        return self.mlp(fprime.mean(1))  # (B,2)


class AdaGate(nn.Module):
    def __init__(self, cfg, tiny_test=False):
        super().__init__()
        m, g, d = cfg["model"], cfg["gate"], cfg["data"]
        D = m["qformer_dim"]
        self.k, self.n_q = d["window_k"], m["n_query"]
        self.qformer = LSQformer(d["feat_dim"], D, m["n_query"], m["n_memory"], m["qformer_layers"], m["qformer_heads"])
        self.planner = WaypointPlanner(D, m["planner_hidden"], m["n_waypoints"], m.get("use_target_point", False))
        llm_dtype = getattr(torch, m["llm_dtype"]) if torch.cuda.is_available() else torch.float32
        rc = m.get("risk_channel", False)
        if m.get("text_oracle", False):
            from .instr import N_NAV_CLS
            self.slow = OracleSlow(D, m["n_query"], N_NAV_CLS, risk_channel=rc)
        else:
            self.slow = SlowPath(cfg["paths"]["llm_name"], D, m["n_query"], m["llm_lora"], m["lora_r"], m["lora_alpha"],
                                 m["lora_dropout"], llm_dtype, tiny_test=tiny_test, risk_channel=rc)
        self.gate = ConnectorW(D)
        self.inject = nn.Linear(D, D)  # PMF: f'' → memory 주입 (n_q == n_memory 가정)
        assert m["n_query"] == m["n_memory"], "PMF 단순 주입은 n_query == n_memory 를 가정"
        self.tau, self.margin_d = g["gumbel_tau"], g["margin_d"]
        self.delta_mode = g.get("delta_mode", "marginal")   # "marginal"(AdaDrive 원안) | "frame_value"
        self.veto = None   # v2 사후 veto 규칙 집합 (예: {"A","B"}), learned 모드 롤아웃에만 적용. eval_frames --veto 로 설정

    def set_tau(self, tau):
        self.tau = tau

    def theta_from_logits(self, logits, mode, hard_eval):
        """θ_T (B,) ∈ [0,1]: CALL 가중치. 학습(learned)은 Gumbel-Softmax straight-through, 평가는 argmax."""
        B = logits.size(0)
        if mode == "fast":
            return torch.zeros(B, device=logits.device), torch.zeros(B, device=logits.device)
        if mode == "llm":
            return torch.ones(B, device=logits.device), torch.ones(B, device=logits.device)
        p_call = F.softmax(logits.float(), -1)[:, 1]
        if self.training and not hard_eval:
            y = F.gumbel_softmax(logits.float(), tau=self.tau, hard=True)[:, 1]   # straight-through
            return y, p_call
        return (p_call > 0.5).float(), p_call

    def veto_mask(self, nav_cls, tpx, W_llm):
        """경로 일관성 veto (GT 불필요). 좌표 관례: 좌회전 x<0.
        A: 주어진 지시(좌/우) ↔ 목표점 방향 반대  → 지시문이 경로와 모순 (틀린 지시문 탐지)
        B: LLM 출력 마지막 웨이포인트 ↔ 목표점 방향 반대 → LLM 이 경로와 반대로 꺾으려 함"""
        lr = (nav_cls == 1) | (nav_cls == 2)
        exp = torch.where(nav_cls == 1, -torch.ones_like(tpx), torch.ones_like(tpx))
        v = torch.zeros_like(lr)
        if "A" in self.veto:
            v = v | (lr & (tpx.abs() > 1.0) & (torch.sign(tpx) != exp))
        if "B" in self.veto:
            wlx = W_llm[:, -1, 0].float()
            v = v | (lr & (tpx.abs() > 1.0) & (wlx.abs() > 0.3) & (torch.sign(wlx) != torch.sign(tpx)))
        return v

    def _rollout(self, feats, fpp, tp, speed, wp, mode, hard_eval, nav_cls=None):
        """프레임별 게이트 + 플래너 + PMF. mode: learned / fast(θ≡0) / llm(θ≡1)."""
        B, k = feats.shape[:2]
        mem = self.qformer.init_memory(B)
        out = {key: [] for key in ("W_fast", "W_llm", "W_out", "L_fast", "L_llm", "L_out", "theta", "p_call", "logits", "veto")}
        for t in range(k):
            fp, mem = self.qformer(feats[:, t], mem)
            logits = self.gate(fp)
            theta, p_call = self.theta_from_logits(logits, mode, hard_eval)
            W_fast = self.planner(fp, tp[:, t], speed[:, t])
            W_llm = self.planner(fp + fpp[:, t], tp[:, t], speed[:, t])
            veto = torch.zeros(B, dtype=torch.bool, device=feats.device)
            if self.veto and mode == "learned" and nav_cls is not None:
                veto = self.veto_mask(nav_cls, tp[:, t, 0].float(), W_llm)
                theta = theta * (~veto).float()
            out["veto"].append(veto.float())
            W_out = self.planner(fp + theta[:, None, None] * fpp[:, t], tp[:, t], speed[:, t])
            gt = wp[:, t]
            l1 = lambda W: (W - gt).abs().mean((1, 2))
            out["W_fast"].append(W_fast); out["W_llm"].append(W_llm); out["W_out"].append(W_out)
            out["L_fast"].append(l1(W_fast)); out["L_llm"].append(l1(W_llm)); out["L_out"].append(l1(W_out))
            out["theta"].append(theta); out["p_call"].append(p_call); out["logits"].append(logits)
            mem = mem + theta[:, None, None] * self.inject(fpp[:, t])          # PMF
        return {key: torch.stack(v, 1) for key, v in out.items()}

    def forward(self, batch, mode="learned", hard_eval=False):
        """batch: feats (B,k,106,256), wp (B,k,5,2), tp (B,k,2), speed (B,k), text [B]
        반환 dict (모두 (B,k,...)): W_fast, W_llm, W_out, L_fast, L_llm, L_out, theta, p_call, logits,
          delta_marginal = L_fast − L_llm  (AdaDrive 원안: 같은 프레임 즉시 이득, PMF memory 는 현재 게이트 결정을 따름)
          delta_value    = L_out(θ≡0 롤아웃) − L_out(θ≡1 롤아웃)  (프레임 가치: LLM 항상 끔 vs 항상 켬, memory 포함)
          delta          = gate.delta_mode 에 따라 둘 중 하나 (게이트 loss·평가 기본)
        """
        feats, tp, speed, wp = batch["feats"], batch["tp"], batch["speed"], batch["wp"]
        B, k = feats.shape[:2]
        # 1) LS-Qformer 1차 통과(주입 없음) → f' → LLM 한 번 (항상 실행)
        mem = self.qformer.init_memory(B)
        fprimes = []
        for t in range(k):
            fp, mem = self.qformer(feats[:, t], mem)
            fprimes.append(fp)
        fprime = torch.stack(fprimes, 1)                                       # (B,k,n_q,D)
        fpp = self.slow(fprime, batch["text"], batch.get("nav_cls"), batch.get("risk_cls"))   # (B,k,n_q,D)
        # 2) 요청 모드 롤아웃 + 가치 Δ 용 두 롤아웃 (qformer/플래너만이라 저렴)
        out = self._rollout(feats, fpp, tp, speed, wp, mode, hard_eval, nav_cls=batch.get("nav_cls"))
        out["delta_marginal"] = out["L_fast"] - out["L_llm"]
        if self.delta_mode == "frame_value" or not self.training:
            o0 = self._rollout(feats, fpp, tp, speed, wp, "fast", hard_eval)
            o1 = self._rollout(feats, fpp, tp, speed, wp, "llm", hard_eval)
            out["L_off"], out["L_on"] = o0["L_out"], o1["L_out"]
            out["delta_value"] = o0["L_out"] - o1["L_out"]
        out["delta"] = out["delta_value"] if (self.delta_mode == "frame_value" and "delta_value" in out) else out["delta_marginal"]
        return out


def gate_loss(out, margin_d, lambda_harm=0.0):
    """AdaDrive comparative loss: L_ada = π(L_llm + max(d − Δ, 0)) + (1 − π) L_fast.
    π 는 straight-through Gumbel 샘플(theta), L 항은 detach → 게이트만 학습한다.
    delta_mode=frame_value 면 L_fast/L_llm 자리에 항상-끔/항상-켬 롤아웃 손실(L_off/L_on)을 쓴다.

    trust-aware v1 (lambda_harm > 0): 해로움 항 + λ_h · π · max(−Δ, 0).
      원안 손실의 π 에 대한 기울기는 −Δ + max(d − Δ, 0) 이라 Δ<0 인 프레임도 '도움 안 됨'(0<Δ<d) 과 같은 꼴로만
      눌린다(라벨이 사실상 Δ>d 이진). 해로움 항은 Δ<0 일 때만 |Δ| 에 비례해 추가로 눌러 '해로운 호출' 을 별도 신호로 만든다."""
    pi = out["theta"]
    if "L_off" in out and "L_on" in out and out["delta"] is out.get("delta_value"):
        Lf, Ll = out["L_off"].detach(), out["L_on"].detach()
    else:
        Lf, Ll = out["L_fast"].detach(), out["L_llm"].detach()
    dlt = out["delta"].detach()
    L = pi * (Ll + F.relu(margin_d - dlt)) + (1 - pi) * Lf
    if lambda_harm > 0:
        L = L + lambda_harm * pi * F.relu(-dlt)
    return L.mean()


def total_loss(out, cfg, gate_on=True):
    g = cfg["gate"]
    L = out["L_out"].mean() + g["lambda_fast"] * out["L_fast"].mean() + out["L_llm"].mean()
    if "L_off" in out:   # 순수 모드 롤아웃도 플래너 학습에 포함 (평가가 이 모드들로 이뤄지므로)
        L = L + 0.5 * (out["L_off"].mean() + out["L_on"].mean())
    La = gate_loss(out, g["margin_d"], g.get("lambda_harm", 0.0)) if gate_on else torch.zeros((), device=L.device)
    with torch.no_grad():   # 모니터링: 해로운 프레임(Δ<0) 비율과 그중 호출 비율
        harm = (out["delta"] < 0).float()
        harm_frac = harm.mean().item()
        harm_call = (out["theta"] * harm).sum().item() / max(harm.sum().item(), 1.0)
    return L + g["lambda_ada"] * La, dict(L_out=out["L_out"].mean().item(), L_fast=out["L_fast"].mean().item(),
                                          L_llm=out["L_llm"].mean().item(), L_ada=La.item(),
                                          call_rate=out["theta"].mean().item(), delta=out["delta"].mean().item(),
                                          harm_frac=harm_frac, harm_call=harm_call)


def trainable_state_dict(model):
    """frozen LLM 베이스 가중치는 빼고 저장 (LoRA + 나머지 모듈)."""
    return {k: v for k, v in model.state_dict().items() if not (k.startswith("slow.llm.") and "lora" not in k)}

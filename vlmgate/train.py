"""torchrun --standalone --nproc_per_node=N -m vlmgate.train --config configs/default.yaml --run-name gate_v1

- 처음 gate_warmup_epochs 동안은 L_ada 없이 fast/llm planner 만 학습 → Δ 히스토그램 저장 (runs/<run>/delta_hist_ep*.npy)
- --auto-d-quantile q 를 주면 warmup 끝에 d ← 2·quantile(Δ, q) 로 재보정 (CALL iff Δ > d/2)
- 체크포인트: runs/<run>/last.pt, ep{N}.pt (frozen LLM 베이스 제외)
"""
import argparse, os, time, json, math, random
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .common import load_config
from .data import WindowDataset, collate
from .model import AdaGate, total_loss, trainable_state_dict


def setup_dist():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(rank % torch.cuda.device_count())
        return rank, world, True
    return 0, 1, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-name", dest="run", default="gate_v1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--auto-d-quantile", type=float, default=None)
    ap.add_argument("--margin-d", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="디버그용")
    ap.add_argument("--tiny-test", action="store_true", help="초소형 LLM (다운로드 없음)")
    ap.add_argument("--auto-d-every-epoch", action="store_true", help="warmup 뒤 매 epoch 끝에 d 를 다시 분위수로 재보정 (Δ 가 학습 중 줄어드는 것 보정)")
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lr-llm", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--preturn-oversample", type=int, default=None, help="회전 직전 프레임 윈도우 반복 배수 (학습 샘플링에만)")
    ap.add_argument("--gate-warmup-epochs", type=int, default=None)
    ap.add_argument("--text-oracle", action="store_true", help="대조 실험: LLM 대신 지시문 클래스 임베딩 (텍스트 접지 상한)")
    ap.add_argument("--delta-mode", choices=["marginal", "frame_value"], default=None,
                    help="marginal = AdaDrive 원안(같은 프레임 즉시 이득) / frame_value = 항상끔 vs 항상켬 롤아웃 차이")
    # 2단계 학습: 플래너가 못 본 청크로 게이트만 학습 (train 청크를 planner-set / gate-set 으로 결정적 분할)
    ap.add_argument("--stage", choices=["joint", "planner", "gate"], default="joint",
                    help="joint = AdaDrive 원안 / planner = planner-set 청크로 전체 학습 / gate = 체크포인트 얼리고 gate-set 청크로 ConnectorW 만")
    ap.add_argument("--planner-frac", type=float, default=0.75, help="train 청크 중 planner-set 비율")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--init-ckpt", default=None, help="stage=gate: 얼릴 플래너/LLM 체크포인트")
    ap.add_argument("--lr-gate", type=float, default=1e-3)
    ap.add_argument("--risk-channel", action="store_true", help="원인 실험: slow path 에 프레임별 위험 클래스(전문가 플래그) 채널 추가")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--lambda-harm", type=float, default=None, help="trust-aware v1: 해로운 호출(Δ<0) 페널티 계수 λ_h (0 = 원안)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.margin_d is not None:
        cfg["gate"]["margin_d"] = args.margin_d
    if args.lambda_harm is not None:
        cfg["gate"]["lambda_harm"] = args.lambda_harm
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.lora_r is not None:
        cfg["model"]["lora_r"] = args.lora_r; cfg["model"]["lora_alpha"] = 2 * args.lora_r
    if args.lr_llm is not None:
        cfg["train"]["lr_llm"] = args.lr_llm
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.preturn_oversample is not None:
        cfg["data"]["preturn_oversample"] = args.preturn_oversample
    if args.gate_warmup_epochs is not None:
        cfg["train"]["gate_warmup_epochs"] = args.gate_warmup_epochs
    if args.text_oracle:
        cfg["model"]["text_oracle"] = True
    if args.delta_mode is not None:
        cfg["gate"]["delta_mode"] = args.delta_mode
    if args.risk_channel:
        cfg["model"]["risk_channel"] = True
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    tr = cfg["train"]
    rank, world, ddp = setup_dist()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(tr["seed"] + rank); random.seed(tr["seed"] + rank); np.random.seed(tr["seed"] + rank)
    run_dir = os.path.join(cfg["paths"]["runs_root"], args.run)
    os.makedirs(run_dir, exist_ok=True)
    log = (lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)) if rank == 0 else (lambda *a: None)

    train_chunks = None
    if args.stage in ("planner", "gate"):
        from .common import load_chunks
        allch = load_chunks(cfg)
        if any(c["split"] in ("train_p", "train_g") for c in allch):   # resplit.py: 경로 단위 분할
            pset = [c for c in allch if c["split"] == "train_p"]
            gset = [c for c in allch if c["split"] == "train_g"]
        else:
            allc = [c for c in allch if c["split"] == "train"]
            rs = np.random.RandomState(args.split_seed); perm = rs.permutation(len(allc))
            n_p = int(round(args.planner_frac * len(allc)))
            pset, gset = [allc[i] for i in perm[:n_p]], [allc[i] for i in perm[n_p:]]
        train_chunks = pset if args.stage == "planner" else gset
        log(f"stage={args.stage}: planner-set {len(pset)} 청크, gate-set {len(gset)} 청크 (seed {args.split_seed}) → 이번 학습 {len(train_chunks)} 청크")
        if args.stage == "gate":
            cfg["train"]["gate_warmup_epochs"] = 0
            cfg["gate"]["delta_mode"] = cfg["gate"].get("delta_mode", "frame_value") if args.delta_mode is None else args.delta_mode
    ds = WindowDataset(cfg, splits=("train", "train_p", "train_g"), train=True, chunks=train_chunks)
    log(f"train windows {len(ds):,} from {len(ds.chunks)} chunks (회전 지시문 {ds.turn_frac:.1%}, 회전 직전 {ds.preturn_frac:.1%}; "
        f"turn x{cfg['data'].get('turn_oversample', 1)}, preturn x{cfg['data'].get('preturn_oversample', 1)}; lora_r {cfg['model']['lora_r']}, lr_llm {cfg['train']['lr_llm']}; "
        f"delta_mode {cfg['gate'].get('delta_mode', 'marginal')}; text_oracle {cfg['model'].get('text_oracle', False)}; risk_channel {cfg['model'].get('risk_channel', False)}; seed {cfg['train']['seed']}; lambda_harm {cfg['gate'].get('lambda_harm', 0.0)})")
    sampler = DistributedSampler(ds, shuffle=True) if ddp else None
    dl = DataLoader(ds, batch_size=tr["batch_size"], shuffle=sampler is None, sampler=sampler,
                    num_workers=tr["num_workers"], collate_fn=collate, pin_memory=True, drop_last=True,
                    persistent_workers=tr["num_workers"] > 0)

    if args.stage == "gate" and args.init_ckpt:   # 학습 때 CLI 로 바꾼 모델 설정 복원 (text_oracle, lora_r 등)
        ck0 = torch.load(args.init_ckpt, map_location="cpu")
        for key in ("text_oracle", "lora_r", "lora_alpha", "risk_channel"):
            if key in ck0.get("cfg", {}).get("model", {}):
                cfg["model"][key] = ck0["cfg"]["model"][key]
    model = AdaGate(cfg, tiny_test=args.tiny_test).to(device)
    if args.stage == "gate":
        assert args.init_ckpt, "--stage gate 는 --init-ckpt 필요"
        missing, unexpected = model.load_state_dict(ck0["model"], strict=False)
        log(f"init from {args.init_ckpt} (missing {len(missing)}, unexpected {len(unexpected)})")
        for n_, p_ in model.named_parameters():
            p_.requires_grad_(n_.startswith("gate."))          # ConnectorW 만 학습
        cfg["train"]["lr"] = args.lr_gate
        model.gate.apply(lambda m_: m_.reset_parameters() if hasattr(m_, "reset_parameters") else None)  # 게이트는 새로
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable params {n_tr/1e6:.1f} M")
    llm_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("slow.llm.")]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("slow.llm.")]
    opt = torch.optim.AdamW([{"params": other, "lr": tr["lr"]}, {"params": llm_params, "lr": tr["lr_llm"]}],
                            weight_decay=tr["weight_decay"], betas=(0.9, 0.98))
    steps_per_epoch = len(dl)
    total_steps = steps_per_epoch * tr["epochs"]
    def lr_lambda(s):
        if s < tr["warmup_steps"]:
            return (s + 1) / tr["warmup_steps"]
        p = (s - tr["warmup_steps"]) / max(1, total_steps - tr["warmup_steps"])
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    step, start_ep = 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, start_ep = ck["step"], ck["epoch"] + 1
        cfg["gate"]["margin_d"] = ck.get("margin_d", cfg["gate"]["margin_d"])
        log(f"resumed from {args.resume} step {step} epoch {start_ep} d={cfg['gate']['margin_d']}")
    if ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=True)
    core = model.module if ddp else model
    use_amp = device.type == "cuda"
    g = cfg["gate"]

    for ep in range(start_ep, tr["epochs"]):
        if sampler: sampler.set_epoch(ep)
        gate_on = ep >= tr["gate_warmup_epochs"]
        model.train()
        deltas, t0, agg = [], time.time(), {}
        for it, batch in enumerate(dl):
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            tau = max(g["gumbel_tau_min"], g["gumbel_tau"] * (1 - step / max(1, g["gumbel_anneal_steps"])))
            core.set_tau(tau)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(batch, mode="learned")
                loss, stats = total_loss(out, cfg, gate_on=gate_on)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in core.parameters() if p.requires_grad], tr["grad_clip"])
            opt.step(); sched.step(); step += 1
            deltas.append(out["delta"].detach().float().flatten().cpu())
            for k, v in stats.items(): agg[k] = agg.get(k, 0) + v
            if step % tr["log_every"] == 0:
                n = tr["log_every"]
                log(f"ep{ep} it{it}/{steps_per_epoch} step{step} loss {loss.item():.4f} " +
                    " ".join(f"{k} {v/n:.4f}" for k, v in agg.items()) +
                    f" lr {sched.get_last_lr()[0]:.2e} tau {tau:.2f} d {g['margin_d']:.3f} gate {'on' if gate_on else 'off'} "
                    f"{(time.time()-t0)/n:.2f}s/it")
                agg, t0 = {}, time.time()
            if step % tr["save_every"] == 0 and rank == 0:
                torch.save(dict(model=trainable_state_dict(core), opt=opt.state_dict(), sched=sched.state_dict(),
                                step=step, epoch=ep, margin_d=g["margin_d"], cfg=cfg), os.path.join(run_dir, "last.pt"))
            if args.max_steps and step >= args.max_steps:
                break
        # Δ 히스토그램 (rank 0 만; DDP 면 각 rank 의 일부지만 분포 보는 데는 충분)
        d_all = torch.cat(deltas).numpy() if deltas else np.zeros(0)
        if rank == 0 and len(d_all):
            np.save(os.path.join(run_dir, f"delta_ep{ep}.npy"), d_all.astype(np.float32))
            q = np.quantile(d_all, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            log(f"ep{ep} Δ quantiles 10/25/50/75/90/95 % = {np.round(q, 4).tolist()}  P(Δ>d/2)={np.mean(d_all > g['margin_d']/2):.3f}")
            if args.auto_d_quantile is not None and (ep == tr["gate_warmup_epochs"] - 1 or (args.auto_d_every_epoch and ep >= tr["gate_warmup_epochs"] - 1)):
                new_d = float(2 * np.quantile(d_all, args.auto_d_quantile))
                log(f"d 재보정: {g['margin_d']:.4f} → {new_d:.4f} (quantile {args.auto_d_quantile}, ep{ep})")
                g["margin_d"] = new_d
        if ddp:  # d 동기화
            t = torch.tensor([g["margin_d"]], device=device); dist.broadcast(t, 0); g["margin_d"] = float(t.item())
        if rank == 0:
            ck = dict(model=trainable_state_dict(core), opt=opt.state_dict(), sched=sched.state_dict(),
                      step=step, epoch=ep, margin_d=g["margin_d"], cfg=cfg, args=vars(args))
            torch.save(ck, os.path.join(run_dir, f"ep{ep}.pt")); torch.save(ck, os.path.join(run_dir, "last.pt"))
            json.dump(dict(step=step, epoch=ep, margin_d=g["margin_d"]), open(os.path.join(run_dir, "state.json"), "w"))
        if args.max_steps and step >= args.max_steps:
            break
    if ddp:
        dist.destroy_process_group()
    log("done")


if __name__ == "__main__":
    main()

import contextlib
"""AdaDrive v2 학습 (논문 원안: 한 번에 함께 학습, warmup 뒤 L_ada).

torchrun --standalone --nproc_per_node=4 -m vlmgate.train_v2 --config configs/adadrive_v2.yaml --run-name A2_base
  --splits train            : 학습에 쓸 chunks.json split (공식 분할이면 train, 타운 분리 실험이면 train_p,train_g)
  --set gate.l1_reduction=sum model.qformer_text=true ...   : config 덮어쓰기 (점 경로)
"""
import argparse, os, time, json, math, random
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .common import load_config
from .data import WindowDataset, collate
from .model_v2 import AdaDriveV2, loss_v2


def set_path(cfg, key, val):
    d = cfg
    ks = key.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    try:
        val = json.loads(val)
    except Exception:
        pass
    d[ks[-1]] = val


def trainable_sd(model):
    return {k: v for k, v in model.state_dict().items()
            if not (k.startswith("slow.llm.") and "lora" not in k and not model.cfg["model"].get("save_full_llm", False))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/adadrive_v2.yaml")
    ap.add_argument("--run-name", dest="run", required=True)
    ap.add_argument("--splits", default="train")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="가중치만 불러와 새로 학습 (optimizer·epoch 초기화)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--train-only", default=None, choices=[None, "risk_lora", "gate", "lora", "llm_full", "slow_planner", "planner", "all_full"], help="risk_lora: 위험 adapter(lora_*.risk.*) 만 학습, 나머지 전부 동결")
    ap.add_argument("--risk-only", action="store_true", help="윈도우 끝 프레임이 위험(r=1)인 샘플만 학습 (위험 전용 LoRA)")
    ap.add_argument("--risk-mix", action="store_true", help="위험 윈도우 전부 + 같은 수의 평소 윈도우 (seed 0)")
    ap.add_argument("--tiny-test", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="실데이터 없이 무작위 텐서로 학습 루프만 점검")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1); set_path(cfg, k, v)
    tr, g = cfg["train"], cfg["gate"]

    ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl"); torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())
    rank = dist.get_rank() if ddp else 0
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(tr["seed"] + rank); random.seed(tr["seed"] + rank); np.random.seed(tr["seed"] + rank)
    run_dir = os.path.join(cfg["paths"]["runs_root"], args.run); os.makedirs(run_dir, exist_ok=True)
    log = (lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)) if rank == 0 else (lambda *a: None)

    # 데이터: 시퀀스 길이 L 의 윈도우 (window_k 자리에 seq_len), 5 Hz
    dcfg = json.loads(json.dumps(cfg)); dcfg["data"]["window_k"] = cfg["data"]["seq_len"]
    if args.synthetic:
        L = cfg["data"]["seq_len"]
        class Syn(torch.utils.data.Dataset):
            def __len__(self): return 64
            def __getitem__(self, i):
                return dict(feats=torch.randn(L, 106, 256), wp=torch.randn(L, 5, 2), tp=torch.zeros(L, 2),
                            speed=torch.rand(L) * 8, text="Turn left at the next intersection.", chunk_idx=0,
                            frames=torch.arange(L), nav_cls=torch.tensor(1), risk_cls=torch.zeros(L, dtype=torch.long), brake=torch.zeros(L))
        ds = Syn()
    else:
        ds = WindowDataset(dcfg, splits=tuple(args.splits.split(",")), train=True)
        if args.risk_only:
            n0 = len(ds.index); ds.index = [(ci, e) for ci, e in ds.index if ds.risk[ci][e] == 1]
            log(f"risk-only: {n0:,} -> {len(ds.index):,} windows")
        elif args.risk_mix:
            random.seed(0)
            pos=[(ci,e) for ci,e in ds.index if ds.risk[ci][e]==1]; neg=[(ci,e) for ci,e in ds.index if ds.risk[ci][e]!=1]
            n0=len(ds.index); ds.index = pos + random.sample(neg, min(len(pos), len(neg)))
            log(f"risk-mix: {n0:,} -> {len(ds.index):,} windows (risk {len(pos):,} + normal {len(ds.index)-len(pos):,})")
    log(f"train samples {len(ds):,}  seq_len {cfg['data']['seq_len']}  buffer_k {cfg['model']['buffer_k']}  "
        f"llm_frames {cfg['model']['llm_frames']}  pmf {cfg['model']['pmf']}  planner {cfg['model']['planner']}  "
        f"qformer_text {cfg['model']['qformer_text']}  lora {cfg['model']['llm_lora']}  l1 {g['l1_reduction']}  d {g['margin_d']}")
    sampler = DistributedSampler(ds, shuffle=True) if ddp else None
    dl = DataLoader(ds, batch_size=tr["batch_size"], shuffle=sampler is None, sampler=sampler, num_workers=tr["num_workers"],
                    collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=tr["num_workers"] > 0)

    model = AdaDriveV2(cfg, tiny_test=args.tiny_test).to(device)
    if cfg["model"].get("grad_ckpt", False):
        model.slow.llm.gradient_checkpointing_enable()
        if hasattr(model.slow.llm, "enable_input_require_grads"): model.slow.llm.enable_input_require_grads()
    if args.train_only == "risk_lora":
        model.slow.use_adapter("risk")
        for n, p in model.named_parameters():
            p.requires_grad_((("lora_" in n) and (".risk." in n)) or ("brake_head" in n))
        log(f"train-only risk_lora: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f} M params")
    if args.train_only == "llm_full":
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("slow.llm."))
        log(f"train-only llm_full (base+LoRA): {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f} M params")
    if args.train_only == "lora":
        for n, p in model.named_parameters():
            p.requires_grad_(("lora_" in n) and (".default." in n))
        log(f"train-only lora(default): {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f} M params")
    if args.train_only == "planner":
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("planner."))
        log(f"train-only planner: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f} M params")
    if args.train_only == "all_full":
        for n, p in model.named_parameters(): p.requires_grad_(True)
        log(f"train-only all_full (everything incl. LLM base): {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f} M params")
    if args.train_only == "slow_planner":
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(("slow.", "planner.")))
        log(f"train-only slow_planner (LLM full + projections + planner): {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f} M params")
    if args.train_only == "gate":
        for n, p in model.named_parameters(): p.requires_grad_(n.startswith(("gate.", "gate_txt.")))
        log(f"train-only gate: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e3:.0f} K params")
    n_pl = sum(p.numel() for p in model.planner.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"planner params {n_pl/1e6:.2f} M, trainable {n_tr/1e6:.1f} M")
    llm_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("slow.llm.")]
    gate_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("gate.", "gate_txt."))]
    oth_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("slow.llm.", "gate.", "gate_txt."))]
    log(f"lr: other {tr['lr']}  llm {tr.get('lr_llm', tr['lr'])}  gate {tr.get('lr_gate', tr['lr'])}  (gate params {sum(p.numel() for p in gate_p)/1e3:.0f} K)")
    opt = torch.optim.AdamW([{"params": oth_p, "lr": tr["lr"]}, {"params": llm_p, "lr": tr.get("lr_llm", tr["lr"])},
                             {"params": gate_p, "lr": tr.get("lr_gate", tr["lr"])}],
                            weight_decay=tr["weight_decay"])
    total = (len(dl) // max(1, int(tr.get("grad_accum", 1)))) * tr["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tr["warmup_steps"]) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    step, start_ep = 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, start_ep = ck["step"], ck["epoch"] + 1
    if args.init and not args.resume:
        ck0 = torch.load(args.init, map_location="cpu")
        miss, unexp = model.load_state_dict(ck0["model"], strict=False)
        log(f"init from {args.init}: missing {len(miss)} unexpected {len(unexp)}")
    if cfg["model"].get("or_gate", False):
        _m = model.module if hasattr(model, "module") else model
        _g = lambda path: {k[5:]: v for k, v in torch.load(path, map_location="cpu")["model"].items() if k.startswith("gate.")}
        _m.gate.head1.load_state_dict(_g(args.init)); _m.gate.head2.load_state_dict(_g(os.environ["VG_OR_HEAD2"]))
        log(f"OR gate: head1 <- {args.init} (frozen), head2 <- {os.environ['VG_OR_HEAD2']} (trained)")
    if cfg["gate"].get("distill_w", 0.0) > 0:
        import copy
        model.gate_teacher = copy.deepcopy(model.gate)
        for p_ in model.gate_teacher.parameters(): p_.requires_grad_(False)
        log("distill: teacher = init gate (frozen)")
    A = max(1, int(tr.get("grad_accum", 1)))
    if ddp:
        model = DDP(model, device_ids=[device.index], static_graph=(A == 1), find_unused_parameters=(A > 1))
    core = model.module if ddp else model
    amp = device.type == "cuda"

    opt.zero_grad(set_to_none=True)
    for ep in range(start_ep, tr["epochs"]):
        if sampler: sampler.set_epoch(ep)
        gate_on = ep >= tr["gate_warmup_epochs"]
        model.train(); deltas, agg, t0 = [], {}, time.time()
        for it, batch in enumerate(dl):
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            core.set_tau(max(g["gumbel_tau_min"], g["gumbel_tau"] * (1 - step / max(1, g["gumbel_anneal_steps"]))))
            sync = (it + 1) % A == 0 or it + 1 == len(dl)
            with (model.no_sync() if (ddp and not sync) else contextlib.nullcontext()):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = model(batch)
                    loss, st = loss_v2(out, cfg, gate_on)
                (loss / A).backward()
            deltas.append(out["delta"].detach().float().flatten().cpu())
            for k, v in st.items(): agg[k] = agg.get(k, 0) + v
            if not sync: continue
            torch.nn.utils.clip_grad_norm_([p for p in core.parameters() if p.requires_grad], tr["grad_clip"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if rank == 0 and step % 4000 == 0:   # 중간 저장: 죽으면 이 에폭을 여기 가중치로 다시 시작
                torch.save(dict(model=trainable_sd(core), opt=opt.state_dict(), sched=sched.state_dict(), step=step, epoch=ep - 1, cfg=cfg), os.path.join(run_dir, "last.pt"))
            if step % tr["log_every"] == 0:
                n = tr["log_every"]
                log(f"ep{ep} it{it}/{len(dl)} " + " ".join(f"{k} {v/(n*A):.4f}" for k, v in agg.items()) +
                    f" tau {core.tau:.2f} gate {'on' if gate_on else 'off'} {(time.time()-t0)/(n*A):.2f}s/it")
                agg, t0 = {}, time.time()
            if args.max_steps and step >= args.max_steps:
                break
        d_all = torch.cat(deltas).numpy()
        if rank == 0:
            q = np.quantile(d_all, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            log(f"ep{ep} Δ(L−L_llm) quantiles 10/25/50/75/90/95 = {np.round(q, 4).tolist()}  "
                f"P(Δ>d/2)={np.mean(d_all > g['margin_d'] / 2):.3f}  (d={g['margin_d']}, l1={g['l1_reduction']})")
            np.save(os.path.join(run_dir, f"delta_ep{ep}.npy"), d_all.astype(np.float32))
            ck = dict(model=trainable_sd(core), opt=opt.state_dict(), sched=sched.state_dict(), step=step, epoch=ep, cfg=cfg)
            torch.save(ck, os.path.join(run_dir, "last.pt"))
            if (ep + 1) % tr.get("save_every_epochs", 5) == 0:
                torch.save(ck, os.path.join(run_dir, f"ep{ep}.pt"))
            json.dump(dict(step=step, epoch=ep), open(os.path.join(run_dir, "state.json"), "w"))
        if args.max_steps and step >= args.max_steps:
            break
    if ddp:
        dist.destroy_process_group()
    log("done")


if __name__ == "__main__":
    main()

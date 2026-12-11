"""세 모드(0 % / 학습 게이트 / 100 %) 프레임 표 생성.

python -m vlmgate.eval_frames --config configs/default.yaml --run gate_v1 --ckpt runs/gate_v1/last.pt --splits val,heldout
→ runs/<run>/frames_val.parquet  (+ --misleading 이면 frames_val_misleading.parquet)

열 (프레임 하나 = 한 행):
  chunk, frame, split, town, weather, nav_id, ev_id, ev_t, ttc_walker, d_walker, ... (프레임 표에서 join)
  theta_logit, p_call, call            : 학습 게이트 (learned 패스)
  L_fast, L_llm, delta                 : learned 패스의 두 플래너 손실 (Δ = L_fast − L_llm)
  L_out_learned, L_out_fast, L_out_llm : 모드별 최종 출력 손실 (fast = LLM 0 %, llm = 100 %)
  delta_nomem                          : fast 패스에서 잰 Δ (PMF 주입 없는 memory 에서 강제 LLM 의 이득)
  margin_d
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import load_config
from .data import WindowDataset, collate
from .model import AdaGate

MODES = ("learned", "fast", "llm")


@torch.no_grad()
def run_pass(model, dl, mode, device, use_amp):
    rows = []
    for batch in dl:
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(b, mode=mode, hard_eval=True)
        B, k = b["frames"].shape
        Wf, Wl = out["W_fast"].float(), out["W_llm"].float()                      # (B,k,5,2) 같은 memory 상태에서 fast/llm 플래너 출력
        dis = (Wf - Wl).abs().mean(dim=(-1, -2))                                    # 불일치 (m, L1 평균)
        dis_x = (Wf - Wl)[..., 0].abs().mean(-1)                                    # 횡방향 불일치
        dis_far = (Wf - Wl)[..., -1, :].abs().mean(-1)                              # 마지막 웨이포인트 불일치
        rows.append(dict(chunk_idx=b["chunk_idx"].repeat_interleave(k).cpu().numpy(),
                         dis=dis.reshape(-1).cpu().numpy(), dis_x=dis_x.reshape(-1).cpu().numpy(),
                         dis_far=dis_far.reshape(-1).cpu().numpy(),
                         wl_x=Wl[..., -1, 0].reshape(-1).cpu().numpy(),             # llm 마지막 웨이포인트 횡좌표 (회전 의도)
                         wf_x=Wf[..., -1, 0].reshape(-1).cpu().numpy(),
                         frame=b["frames"].reshape(-1).cpu().numpy(),
                         theta_logit=(out["logits"][..., 1] - out["logits"][..., 0]).reshape(-1).float().cpu().numpy(),
                         p_call=out["p_call"].reshape(-1).float().cpu().numpy(),
                         call=out["theta"].reshape(-1).float().cpu().numpy(),
                         veto=out["veto"].reshape(-1).float().cpu().numpy(),
                         L_fast=out["L_fast"].reshape(-1).float().cpu().numpy(),
                         L_llm=out["L_llm"].reshape(-1).float().cpu().numpy(),
                         L_out=out["L_out"].reshape(-1).float().cpu().numpy(),
                         delta_marginal=out["delta_marginal"].reshape(-1).float().cpu().numpy(),
                         delta_value=out["delta_value"].reshape(-1).float().cpu().numpy()))
    return pd.DataFrame({k: np.concatenate([r[k] for r in rows]) for k in rows[0]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", "--run-name", dest="run", default="gate_v1")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--splits", default="val,heldout")
    ap.add_argument("--misleading", action="store_true")
    ap.add_argument("--stride", type=int, default=None, help="윈도우 간격(샘플 프레임 단위). 기본 k (겹침 없음)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tiny-test", action="store_true")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--veto", default=None, help="v2 사후 veto 규칙 (예: A,B). learned 모드 롤아웃에서 해당 프레임 호출을 끔")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    use_amp = device.type == "cuda"
    run_dir = os.path.join(cfg["paths"]["runs_root"], args.run); os.makedirs(run_dir, exist_ok=True)

    if args.ckpt:
        ck0 = torch.load(args.ckpt, map_location="cpu")
        for key in ("text_oracle", "lora_r", "lora_alpha", "risk_channel"):   # 학습 때 CLI 로 바꾼 모델 설정 복원
            if key in ck0.get("cfg", {}).get("model", {}):
                cfg["model"][key] = ck0["cfg"]["model"][key]
        if "delta_mode" in ck0.get("cfg", {}).get("gate", {}):
            cfg["gate"]["delta_mode"] = ck0["cfg"]["gate"]["delta_mode"]
    model = AdaGate(cfg, tiny_test=args.tiny_test).to(device)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        cfg["gate"]["margin_d"] = ck.get("margin_d", cfg["gate"]["margin_d"])
        print(f"loaded {args.ckpt} (missing {len(missing)} = frozen LLM base, unexpected {len(unexpected)}) d={cfg['gate']['margin_d']}")
    else:
        print("[warn] --ckpt 없음: 초기화 모델로 파이프라인만 검증")
    model.eval()
    if args.veto:
        model.veto = set(args.veto.split(",")); print(f"veto 규칙 {sorted(model.veto)} 적용 (learned 롤아웃)")

    splits = tuple(args.splits.split(","))
    ds = WindowDataset(cfg, splits=splits, train=False, stride=args.stride, misleading=args.misleading)
    print(f"eval windows {len(ds):,} ({len(ds)*ds.k:,} frames) from {len(ds.chunks)} chunks, splits {splits}, misleading={args.misleading}")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate)
    if args.max_batches:
        from itertools import islice
        dl = list(islice(dl, args.max_batches))

    t0 = time.time()
    res = {m: run_pass(model, dl, m, device, use_amp) for m in MODES}
    print(f"3 passes {time.time()-t0:.0f}s")
    df = res["learned"].rename(columns={"L_out": "L_out_learned"})
    dm = cfg["gate"].get("delta_mode", "marginal")
    df["delta"] = df["delta_value"] if dm == "frame_value" else df["delta_marginal"]   # 게이트가 학습된 Δ 정의를 기본 열로
    df["delta_mode"] = dm
    df["L_out_fast"] = res["fast"]["L_out"].values
    df["L_out_llm"] = res["llm"]["L_out"].values
    for c in ("dis", "dis_x", "dis_far", "wl_x", "wf_x"):                         # 불일치 신호: learned 롤아웃 값이 기본, 순수 모드도 보존
        df[c + "_fast"] = res["fast"][c].values; df[c + "_llm"] = res["llm"][c].values
    df["delta_nomem"] = (res["fast"]["L_fast"] - res["fast"]["L_llm"]).values
    df["margin_d"] = cfg["gate"]["margin_d"]

    # 프레임 표 join
    meta_cols = ["frame", "chunk", "split", "town", "weather", "speed", "nav_id", "is_junction", "command",
                 "notice_id", "ev_id", "ev_frame", "ev_t", "ped_present", "bike_present", "veh_present", "jveh_present",
                 "red_present", "should_brake", "d_walker", "d_vehicle", "ttc_walker", "ttc_vehicle", "new_actor_d"]
    parts = []
    for ci, t in enumerate(ds.tables):
        sub = df[df.chunk_idx == ci]
        m = t[[c for c in meta_cols if c in t.columns]]
        parts.append(sub.merge(m, on="frame", how="left"))
    df = pd.concat(parts, ignore_index=True).drop(columns=["chunk_idx"])
    out = os.path.join(run_dir, "frames_val" + ("_misleading" if args.misleading else "") + ".parquet")
    df.to_parquet(out, index=False)
    print(f"→ {out}  rows {len(df):,}  call rate {df['call'].mean():.3f}  veto rate {df['veto'].mean():.3f}  "
          f"L_out fast/learned/llm = {df['L_out_fast'].mean():.4f}/{df['L_out_learned'].mean():.4f}/{df['L_out_llm'].mean():.4f}")


if __name__ == "__main__":
    main()

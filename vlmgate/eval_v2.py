"""AdaDrive v2 open-loop 평가 (스트리밍, 클립 처음부터 끝까지 5 Hz 로 순차 처리).

v2 에서는 LLM 출력이 메모리로 돌아가지 않으므로(논문 구조) 프레임 t 의 f'·버퍼·f'' 는 호출 결정과 무관하다.
→ 한 번 흘리면서 모든 모드(fast / llm / learned / fixed-interval)의 예측을 동시에 계산할 수 있다.

python -m vlmgate.eval_v2 --ckpt runs/A2_base/last.pt --splits val --out runs/A2_base_eval [--chunk-index i --chunk-stride n]
출력 parquet 열 (v1 분석 스크립트와 호환): L_out_fast, L_out_llm, L_out_learned, L_out_fixed{f}, p_call(=θ), call(=π),
  delta_marginal(=L_fast−L_llm, 논문 Δ), + 프레임 표 원래 열(ttc, actors 등)
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch

from .common import load_config, load_chunks, frames_path, feat_path
from .instr import instruction_text
from .model_v2 import AdaDriveV2, PMFBuffer, l1

WP_COLS = [f"wp_{k}{a}" for k in range(5) for a in "xy"]


@torch.no_grad()
def run_chunk(model, feats, df, si, freqs, device):
    idx = np.arange(0, len(df), si)
    mem = model.qformer.init_memory(1).to(device)
    buf = PMFBuffer(model.k, model.pmf)
    wp = df[WP_COLS].values.astype(np.float32).reshape(-1, 5, 2)
    rows = []
    for j, fr in enumerate(idx):
        r = df.iloc[fr]
        text = [instruction_text(int(r["nav_id"]) if r["nav_id"] == r["nav_id"] else -1, r.get("nav_arg0"), template=0)]
        if model.cfg.get("risk", {}).get("risk_text", False):
            rc = model.cfg.get("risk", {}); _ttc = min(float(r.get("ttc_walker", np.nan)) if r.get("ttc_walker", np.nan) == r.get("ttc_walker", np.nan) else 1e9,
                                               float(r.get("ttc_vehicle", np.nan)) if r.get("ttc_vehicle", np.nan) == r.get("ttc_vehicle", np.nan) else 1e9)
            _evt = float(r.get("ev_t", np.nan)); _ev = (_evt == _evt) and (-rc.get("ev_pre", 10) <= _evt <= rc.get("ev_post", 15))
            if _ttc <= rc.get("ttc_thr", 3.0) or _ev:
                text = [text[0] + " Caution: a pedestrian or vehicle may cut in ahead. Slow down and be ready to stop."]
        f = torch.from_numpy(np.asarray(feats[fr], dtype=np.float32))[None].to(device)
        sp = torch.tensor([float(r["speed"])], device=device)
        gt = torch.from_numpy(wp[fr])[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            temb, tmask = model._text(text, device)
            fp, mem = model.qformer(f, mem, temb, tmask)
            buf.push(fp)
            logits = model.gate(fp)
            theta, pi = model.gate_theta(logits, "learned", False)
            fpp = model.slow(buf.stack(), text)[:, -1]
            W_fast = model.planner(fp, sp)
            W_llm = model.planner(fp + fpp, sp)
            W_fuse = model.planner(fp + theta[:, None, None].to(fp.dtype) * fpp, sp)
            _FS = [float(x) for x in __import__("os").environ.get("VG_FUSE_SCALES", "").split(",") if x]
            W_sc = {a_: model.planner(fp + a_ * fpp, sp) for a_ in _FS}
            _AC = [tuple(float(v) for v in x.split(":")) for x in __import__("os").environ.get("VG_AC_PAIRS", "").split(",") if x]
            W_ac = {ac: model.planner(ac[0] * fp + ac[1] * fpp, sp) for ac in _AC}
        lf, ll, lu = (l1(W, gt, "mean").item() for W in (W_fast, W_llm, W_fuse))
        lon = lambda W: (W.float()[..., 1] - gt[..., 1]).abs().mean().item()   # 전방(y) 오차: 제동/감속에 민감
        lat = lambda W: (W.float()[..., 0] - gt[..., 0]).abs().mean().item()   # 횡(x) 오차: 조향
        lf_lon, ll_lon, lf_lat, ll_lat = lon(W_fast), lon(W_llm), lat(W_fast), lat(W_llm)
        call = float(pi.item())
        row = dict(frame=int(fr), p_call=float(theta.item()), call=call, theta_logit=float((logits[0, 1] - logits[0, 0]).item()),
                   L_fast=lf, L_llm=ll, L_out_fast=lf, L_out_llm=ll, L_out_learned=lu if call else lf,
                   delta_marginal=lf - ll, delta_value=lf - ll, delta=lf - ll,
                   L_fast_lon=lf_lon, L_llm_lon=ll_lon, L_fast_lat=lf_lat, L_llm_lat=ll_lat)
        for (a_, c_), W_ in W_ac.items():
            row[f"L_A{a_:g}_C{c_:g}"] = l1(W_, gt, "mean").item(); row[f"L_A{a_:g}_C{c_:g}_lat"] = lat(W_)
        for a_, W_ in W_sc.items():
            row[f"L_a{a_:g}"] = l1(W_, gt, "mean").item(); row[f"L_a{a_:g}_lat"] = lat(W_); row[f"L_a{a_:g}_lon"] = lon(W_)
        for q in freqs:
            every = max(1, int(round(1 / q)))
            row[f"L_out_fixed{q}"] = ll if j % every == 0 else lf
        rows.append(row)
    out = pd.DataFrame(rows)
    keep = df.iloc[idx].reset_index(drop=True)
    keep = keep[[c for c in keep.columns if c not in out.columns]]
    return pd.concat([out, keep], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--freqs", default="0.1,0.25,0.5")
    ap.add_argument("--chunk-index", type=int, default=0)
    ap.add_argument("--chunk-stride", type=int, default=1)
    ap.add_argument("--tiny-test", action="store_true")
    ap.add_argument("--risk-text", action="store_true", help="위험 프레임 지시문에 경고 문구 추가 (C4 평가용)")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    cfg["paths"] = load_config("configs/adadrive_v2.yaml")["paths"]
    if a.risk_text: cfg.setdefault("risk", {})["risk_text"] = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AdaDriveV2(cfg, tiny_test=a.tiny_test).to(device).eval()
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    print(f"loaded {a.ckpt} missing {len(miss)} (frozen LLM base) unexpected {len(unexp)}", flush=True)
    if os.environ.get("VG_ADAPTER"): model.slow.use_adapter(os.environ["VG_ADAPTER"]); print(f"adapter {os.environ['VG_ADAPTER']}", flush=True)
    splits = set(a.splits.split(","))
    chunks = [c for c in load_chunks(cfg) if c["split"] in splits][a.chunk_index::a.chunk_stride]
    freqs = [float(x) for x in a.freqs.split(",") if x]
    os.makedirs(a.out, exist_ok=True)
    si = cfg["data"]["sample_interval"]
    for i, c in enumerate(chunks):
        name = os.path.basename(c["route"].rstrip("/"))
        dst = os.path.join(a.out, name + ".parquet")
        if os.path.exists(dst):
            continue
        fp, tp = feat_path(cfg, c["route"]), frames_path(cfg, c["route"])
        if not (os.path.exists(fp) and os.path.exists(tp)):
            continue
        t0 = time.time()
        res = run_chunk(model, np.load(fp, mmap_mode="r"), pd.read_parquet(tp), si, freqs, device)
        res["chunk"] = name; res["split"] = c["split"]
        res.to_parquet(dst)
        print(f"[{i+1}/{len(chunks)}] {name} {len(res)} frames {time.time()-t0:.0f}s  "
              f"fast {res.L_out_fast.mean():.4f} learned {res.L_out_learned.mean():.4f} llm {res.L_out_llm.mean():.4f} "
              f"call {res.call.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()

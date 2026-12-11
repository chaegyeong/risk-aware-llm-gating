import sys, os, numpy as np, pandas as pd, torch
import vlmgate.eval_v2 as E
OUT = os.environ["PROBE_OUT"]; os.makedirs(OUT, exist_ok=True)
LABELED = set(pd.read_parquet(os.environ.get("PROBE_LABELS", "outputs/inpath_labels.parquet")).chunk.unique())
PROBE_MAX = int(os.environ.get("PROBE_MAX", "0"))
# 1) 캐시 회피: --out 을 항상 새 폴더로
if "--out" in sys.argv: sys.argv[sys.argv.index("--out") + 1] = os.path.join(OUT, "_eval")
else: sys.argv += ["--out", os.path.join(OUT, "_eval")]
# 2) 라벨 청크만, 경로 포함 매칭. 0개면 중단
_orig_load = E.load_chunks
def load_chunks(cfg):
    cs = _orig_load(cfg)
    keep = [c for c in cs if any(l in str(c["route"]) for l in LABELED)]
    print(f"probe: {len(keep)}/{len(cs)} chunks with labels | ex route: {cs[0]['route'] if cs else None}", flush=True)
    if not keep: sys.exit("NO LABELED CHUNKS MATCHED")
    if PROBE_MAX: keep = sorted(keep, key=lambda c: str(c["route"]))[:PROBE_MAX]
    return keep
E.load_chunks = load_chunks
# 3) 현재 청크 이름 기록 (main 이 run_chunk 직전에 frames_path 호출)
CUR = [None]; _orig_fp = E.frames_path
def frames_path(cfg, r):
    CUR[0] = os.path.basename(str(r).rstrip("/")); return _orig_fp(cfg, r)
E.frames_path = frames_path
_orig_run = E.run_chunk
def run_chunk(model, feats, df, si, freqs, device):
    cap = {"fp": [], "buf": [], "fpp": []}
    h1 = model.qformer.register_forward_hook(lambda m, i, o: cap["fp"].append(o[0].detach().float().mean(1).cpu()))
    def slow_hook(m, i, o):
        cap["buf"].append(i[0].detach().float().mean(dim=(1, 2)).cpu())
        cap["fpp"].append(o[:, -1].detach().float().mean(1).cpu())
    h2 = model.slow.register_forward_hook(slow_hook)
    try: res = _orig_run(model, feats, df, si, freqs, device)
    finally: h1.remove(); h2.remove()
    arr = {k: torch.cat(v).numpy() for k, v in cap.items() if v}
    n = len(res)
    if any(len(v) != n for v in arr.values()):
        print(f"  [warn] {CUR[0]}: rows {n} vs { {k: len(v) for k, v in arr.items()} } -> keep last n", flush=True)
    arr = {k: v[-n:] for k, v in arr.items()}
    np.savez_compressed(f"{OUT}/{CUR[0]}.npz", frame=res["frame"].values.astype(int), **arr)
    print(f"  saved {CUR[0]} n={n}", flush=True)
    return res
E.run_chunk = run_chunk
E.main()

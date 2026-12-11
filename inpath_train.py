"""학습 청크 in-path 라벨. python inpath_train.py <part> <nparts> → outputs/inpath_train/part_<part>.parquet"""
import pandas as pd, numpy as np, json, os, sys
from multiprocessing import Pool
sys.argv += ["0", "1"][len(sys.argv)-1:]
part, nparts = int(sys.argv[1]), int(sys.argv[2])
exec(open("inpath_auroc.py").read().split("def one(")[0].split("MODELS = [")[0])   # imports + find + load_meas 는 안 쓰고
src = open("inpath_auroc.py").read()
exec("def load_meas" + src.split("def load_meas")[1].split("jobs = []")[0])      # load_meas, one 정의
chunks = [os.path.basename(c["route"].rstrip("/")) for c in json.load(open("data/full_train.json"))]
chunks = sorted(chunks)[part::nparts]
jobs = []
for c in chunks:
    p = f"data/frames/{c}.parquet"
    if not os.path.exists(p): continue
    t = pd.read_parquet(p, columns=["frame", "ttc_walker", "ttc_vehicle"])
    fw = t.frame[t.ttc_walker.fillna(1e9) <= 3].astype(int).tolist()
    fv = t.frame[t.ttc_vehicle.fillna(1e9) <= 3].astype(int).tolist()
    if fw or fv: jobs.append((c, fw, fv))
print(f"part {part}/{nparts}: {len(chunks)} chunks, {len(jobs)} with TTC<=3 frames", flush=True)
rows = []
with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
    for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
        rows += r
        if i % 100 == 0: print(f"  {i}/{len(jobs)} rows {len(rows)}", flush=True)
os.makedirs("outputs/inpath_train", exist_ok=True)
pd.DataFrame(rows, columns=["chunk", "frame", "kind", "inpath"]).to_parquet(f"outputs/inpath_train/part_{part}.parquet")
print("done", len(rows))

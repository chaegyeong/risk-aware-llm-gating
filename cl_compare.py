import sys, json, glob, numpy as np
from scipy.stats import wilcoxon
def recs(dirs):
    out = {}
    for d in dirs:
        try:
            for x in json.load(open(d+"/result.json"))["_checkpoint"]["records"]:
                out[x["route_id"]] = (x["scores"]["score_composed"], x["scores"]["score_penalty"])
        except Exception: pass
    return out
def runs(pre):   # 분할(_pN_)이면 회차별로 합침
    ds = glob.glob(f"runs/cl/{pre}_r*_*")
    groups = {}
    for d in ds:
        k = d.split("/")[-1]; k = k.split("_p")[0] if "_p" in k.split("_r")[-1] else "_".join(k.split("_")[:-1])
        groups.setdefault(k, []).append(d)
    return {k: recs(v) for k, v in sorted(groups.items())}
base = runs("C0d_short_learned")
bmean = {}
for r in base.values():
    for k, v in r.items(): bmean.setdefault(k, []).append(v[0])
bmean = {k: np.mean(v) for k, v in bmean.items()}
for pre in sys.argv[1:]:
    print(f"== {pre}")
    full = []
    for name, r in runs(pre).items():
        if not r: continue
        ds = np.mean([v[0] for v in r.values()]); isc = np.mean([v[1] for v in r.values()])
        b = np.mean([bmean[k] for k in r if k in bmean])
        print(f"  {name:32s} {len(r):2d}/16  DS {ds:5.1f}  IS {isc:.2f}  (같은경로 기준 {b:5.1f}, {ds-b:+5.1f})")
        if len(r) == 16: full.append(r)
    if full:
        per = {k: np.mean([r[k][0] for r in full]) for k in full[0]}
        diff = np.array([per[k] - bmean[k] for k in per])
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        print(f"  → 완주 {len(full)}회  DS {np.mean([np.mean([v[0] for v in r.values()]) for r in full]):.1f}  "
              f"IS {np.mean([np.mean([v[1] for v in r.values()]) for r in full]):.2f}  "
              f"경로별 짝비교 {diff.mean():+.1f} (기준보다 나은 경로 {np.sum(diff>0)}/16, p={p:.3f})")

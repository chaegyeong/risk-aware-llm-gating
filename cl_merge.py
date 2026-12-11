import sys, json, glob, numpy as np
# 사용: python cl_merge.py C5_short_learned   → r0,r1,r2 각각 p0~p3 합쳐서 출력
pre = sys.argv[1]
for rd in sorted({d.split("_p")[0] for d in glob.glob(f"runs/cl/{pre}_r*_p*_*")}):
    recs = {}
    for d in glob.glob(rd + "_p*_*"):
        try: recs.update({x["route_id"]: x["scores"] for x in json.load(open(d+"/result.json"))["_checkpoint"]["records"]})
        except Exception: pass
    if recs:
        ds = np.mean([s["score_composed"] for s in recs.values()]); isc = np.mean([s["score_penalty"] for s in recs.values()])
        print(f"{rd.split('/')[-1]:28s} {len(recs):2d}/16경로  DS {ds:5.1f}  IS {isc:.2f}")

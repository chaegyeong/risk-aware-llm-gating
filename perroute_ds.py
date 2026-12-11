import json, glob, sys, collections
def load(tag):
    R = collections.defaultdict(dict)
    for d in glob.glob(f"runs/cl/{tag}_r[0-9]_p*_*"):
        k = d.split(tag + "_r")[1][0]
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        for r in rec:
            s = r["scores"]; R[r["route_id"]][k] = (s["score_composed"], s["score_route"], s["score_penalty"])
    return R
B, G = load(sys.argv[1]), load(sys.argv[2])
print(f"{'route':18s} {'B DS r0/r1/r2':>18s} | {'G DS r0/r1/r2':>18s} | B평균  G평균   차 | G 최고런 DS/RC/IS")
for rt in sorted(set(B) | set(G), key=lambda x: int(x.split("_")[-1])):
    b = [B[rt].get(k, (float('nan'),)*3)[0] for k in "012"]; g = [G[rt].get(k, (float('nan'),)*3)[0] for k in "012"]
    bm, gm = sum(b)/3, sum(g)/3; kb = max("012", key=lambda k: G[rt].get(k, (-1,))[0]); best = G[rt].get(kb, (0,0,0))
    print(f"{rt:18s} {'/'.join(f'{x:5.1f}' for x in b)} | {'/'.join(f'{x:5.1f}' for x in g)} | {bm:5.1f} {gm:5.1f} {gm-bm:+5.1f} | r{kb} {best[0]:.1f}/{best[1]:.1f}/{best[2]:.2f}")

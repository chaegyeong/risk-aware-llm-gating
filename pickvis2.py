import json, glob
W=10
def runs(tag):
    out={}
    for d in sorted(glob.glob(f"runs/cl/{tag}_r*_p[0-3]_*")):
        try: rec=json.load(open(d+"/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        fs=sorted(glob.glob(d+"/steps_*.jsonl"))
        if len(fs)!=len(rec): continue
        for f,r in zip(fs,rec):
            S=[json.loads(l) for l in open(f) if l.strip()]; S=[s for s in S if "theta" in s]
            if len(S)<100: continue
            tf=lambda s: s.get("ttc_f", s.get("ttc",1e9))
            R=[tf(s)<=3 for s in S]; on=[i for i in range(1,len(S)) if R[i] and not R[i-1]]
            walk=sum(1 for i in on if S[i].get("d_w",1e9)<12 or S[i].get("ttc_w",1e9)<=3)
            turns=sum(1 for i in range(1,len(S)) if ("left" in S[i].get("inst","").lower() or "right" in S[i].get("inst","").lower()) and S[i].get("inst")!=S[i-1].get("inst"))
            calls=[i for i,s in enumerate(S) if s["theta"]>0.5]
            cov=sum(any(abs(i-j)<=W for j in calls) for i in on)/len(on) if on else float('nan')
            out.setdefault(r["route_id"],[]).append((d.split("/")[-1][-15:],r["scores"]["score_route"],len(on),walk,turns,cov,len(calls)/len(S)))
    return out
B=runs("L2ep1u2vis_short_learned"); G=runs("G3ndbvis2_short")
print("route            | B run  RC ev walk turn cov call | G run  RC ev walk turn cov call")
for rt in sorted(set(B)&set(G)):
    for b in B[rt]:
        for g in G[rt]:
            if abs(b[1]-g[1])<=15 and g[2]>=2 and g[4]>=1:
                print(f"{rt:16s} | {b[0]} {b[1]:4.0f} {b[2]:2d} {b[3]:3d} {b[4]:3d} {b[5]:4.2f} {b[6]:4.2f} | {g[0]} {g[1]:4.0f} {g[2]:2d} {g[3]:3d} {g[4]:3d} {g[5]:4.2f} {g[6]:4.2f}")

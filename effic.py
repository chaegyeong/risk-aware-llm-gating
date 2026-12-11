import re,glob,json,numpy as np
def run_stats(tag,k):
    T=R=S=U=ST=0
    for d in sorted(glob.glob(f"runs/cl/{tag}_r{k}_p[0-3]_*")):
        L=[l for l in open(d+"/server.log") if "wall" in l]
        m=re.search(r"no-call ([\d.]+) ms \(n=(\d+)\), call ([\d.]+) ms \(n=(\d+)\)",L[-1]); nc,c=float(m[1]),float(m[3])
        rec=json.load(open(d+"/result.json"))["_checkpoint"]["records"]
        for f,r in zip(sorted(glob.glob(d+"/steps_*.jsonl")),rec):
            st=[json.loads(l) for l in open(f) if l.strip()]; st=[s for s in st if "theta" in s]
            T+=sum(c if s["theta"]>0.5 else nc for s in st)/1000; R+=r["scores"]["score_route"]; S+=len(st)
            U+=sum(1 for s in st if s.get("unstuck",0)); ST+=sum(1 for s in st if s.get("speed",1)<0.2)
    return S,T,R,T/R,U,ST/S
for tag in ["L2ep1u2_short_learned","G3ndb_short"]:
    rows=[run_stats(tag,k) for k in range(3)]; a=np.array(rows)
    m=a.mean(0); ci=1.96*a.std(0,ddof=1)/np.sqrt(3)
    print(f"{tag:24s} steps {m[0]:7.0f}±{ci[0]:5.0f}  model {m[1]/60:5.1f}±{ci[1]/60:4.1f} min  ΣRC {m[2]:5.0f}±{ci[2]:3.0f}  s/RC% {m[3]:4.2f}±{ci[3]:4.2f}  unstuck {m[4]:5.0f}±{ci[4]:4.0f}  stopped {100*m[5]:4.1f}±{100*ci[5]:3.1f}%")
    for k,r in enumerate(rows): print(f"   run{k}: steps {r[0]} model {r[1]/60:.1f} min ΣRC {r[2]:.0f} s/RC% {r[3]:.2f} unstuck {r[4]} stopped {100*r[5]:.1f}%")

import re,glob,json,numpy as np
def run_stats(tag,k):
    T=KM=S=TG=0
    for d in sorted(glob.glob(f"runs/cl/{tag}_r{k}_p[0-3]_*")):
        L=[l for l in open(d+"/server.log") if "wall" in l]
        m=re.search(r"no-call ([\d.]+) ms \(n=(\d+)\), call ([\d.]+) ms \(n=(\d+)\)",L[-1]); nc,c=float(m[1]),float(m[3])
        rec=json.load(open(d+"/result.json"))["_checkpoint"]["records"]
        for f,r in zip(sorted(glob.glob(d+"/steps_*.jsonl")),rec):
            st=[json.loads(l) for l in open(f) if l.strip()]; st=[s for s in st if "theta" in s]
            T+=sum(c if s["theta"]>0.5 else nc for s in st)/1000; S+=len(st)
            KM+=r["scores"]["score_route"]/100*r["meta"]["route_length"]/1000; TG+=r["meta"]["duration_game"]
    return KM, S/KM, T/KM, TG/KM, S
for tag in ["L2ep1u2_short_learned","G3ndb_short"]:
    a=np.array([run_stats(tag,k) for k in range(3)]); m=a.mean(0); ci=1.96*a.std(0,ddof=1)/np.sqrt(3)
    print(f"{tag:24s} km/run {m[0]:5.2f}±{ci[0]:4.2f}  steps/km {m[1]:6.0f}±{ci[1]:4.0f}  infer s/km {m[2]:6.1f}±{ci[2]:4.1f}  game s/km {m[3]:6.1f}±{ci[3]:4.1f}")

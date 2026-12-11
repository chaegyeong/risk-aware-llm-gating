import sys, json, glob, numpy as np
# 사용: python gate_latency.py C0d_short_learned_r C2_short_learned_r ...
for pre in sys.argv[1:]:
    lead, miss, n = [], 0, 0
    for d in glob.glob(f"runs/cl/{pre}*"):
        for f in glob.glob(d + "/steps_*.jsonl"):
            rows = [json.loads(l) for l in open(f)]
            i = 0
            while i < len(rows):
                if rows[i]["ttc"] <= 3.0 and (i == 0 or rows[i-1]["ttc"] > 3.0):      # 위험 시작
                    n += 1; j = i; first = None
                    while j < len(rows) and rows[j]["ttc"] <= 3.0:
                        if first is None and rows[j]["learned"] > 0.5: first = rows[j]["ttc"]
                        j += 1
                    if first is None: miss += 1
                    else: lead.append(first)
                    i = j
                else: i += 1
    lead = np.array(lead)
    print(f"{pre:26s} 위험구간 {n:4d}개  호출함 {len(lead)/max(n,1)*100:5.1f}%  "
          f"첫 호출 시점 TTC 중앙값 {np.median(lead) if len(lead) else float('nan'):.2f}s  "
          f"TTC>2s에 호출 {(lead>2).mean()*100 if len(lead) else 0:5.1f}%")

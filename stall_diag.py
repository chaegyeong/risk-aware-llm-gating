import json, glob, math
for tag in ["L2ep1u2_short_learned", "LJep0_short_llm"]:
    print("==", tag)
    for d in sorted(glob.glob(f"runs/cl/{tag}_r0_p[0-3]_*")):
        rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            if r["scores"]["score_route"] >= 99: continue
            S = [json.loads(l) for l in open(f) if l.strip()]; S = [s for s in S if "theta" in s]
            i = len(S) - 1
            while i > 0 and S[i].get("speed", 1) < .1: i -= 1          # 마지막 정지 구간 시작
            stall = S[i + 1:]
            if len(stall) < 50: continue
            wp = [math.hypot(*s["wp_raw"][-1]) if s.get("wp_raw") else -1 for s in stall]
            pre = S[max(0, i - 30):i + 1]
            print(f"  {r['route_id']:18s} stall {len(stall)/10:5.0f}s | wp_far_mean {sum(wp)/len(wp):5.2f} m  brake {sum(s.get('brake',0)>0 for s in stall)/len(stall):.2f}  brake_p {sum(s.get('brake_p',0) for s in stall)/len(stall):.2f} | before stop: d_b {min(s.get('d_b',1e9) for s in pre):.0f} ttc {min(s.get('ttc',1e9) for s in pre):.1f}  inst '{str(stall[0].get('inst'))[:40]}'")

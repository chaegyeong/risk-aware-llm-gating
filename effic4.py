import re, glob, json, numpy as np
def run_stats(tag, k):
    tot_ms = n = km = 0
    dirs = sorted(glob.glob(f"runs/cl/{tag}_r{k}_p[0-3]_*"))
    if not dirs: return None
    for d in dirs:
        L = [l for l in open(d + "/server.log") if "wall" in l]
        if not L: continue
        for name, ms, cnt in re.findall(r"([\w-]+) ([\d.]+) ms \(n=(\d+)\)", L[-1]):
            tot_ms += float(ms) * int(cnt); n += int(cnt)
        for r in json.load(open(d + "/result.json"))["_checkpoint"]["records"]:
            km += r["scores"]["score_route"] / 100 * r["meta"]["route_length"] / 1000
    return tot_ms / n, tot_ms / 1000 / km
rows = [("빠른 경로만", "L2ep1u2_short_fast"), ("LLM 100% (재현 모델)", "L2llm_short"), ("재현 learned", "L2ep1u2_short_learned"),
        ("이중 게이트", "G3ndb_short"), ("단일 게이트 (Ours)", "SG_short"), ("단일 게이트, 헤드1 0.7", "SGh07_short"), ("단일 게이트, 헤드1 0.8", "SGh08_short")]
print("%-22s | 회 | 프레임당 평균 추론 | km당 추론 시간" % "")
for name, tag in rows:
    a = [x for x in (run_stats(tag, k) for k in range(3)) if x]
    if not a: print("%-22s | 결과 없음" % name); continue
    a = np.array(a); m = a.mean(0)
    ci = 1.96 * a.std(0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else [0, 0]
    print("%-22s | %d | %6.1f ± %4.1f ms | %7.0f ± %4.0f s" % (name, len(a), m[0], ci[0], m[1], ci[1]))

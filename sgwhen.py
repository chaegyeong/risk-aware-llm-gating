import glob, json, re, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TURN = re.compile(r"\b(left|right)\b|lane|junction|intersection|roundabout|exit", re.I)
def load(tag, run, rid=None):
    out = []
    for d in sorted(glob.glob("runs/cl/%s_r%s_p[0-9]_*" % (tag, run))):
        rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        for f, r in zip(sorted(glob.glob(d + "/steps_*.jsonl")), rec):
            if rid and not r["route_id"].endswith("_" + rid): continue
            S = [s for s in (json.loads(l) for l in open(f) if l.strip()) if "theta" in s]
            out.append((r, S))
    return out
# 1. 집계
for tag in ["L2ep1u2_short_learned", "SG_short"]:
    C = {}
    for r, S in load(tag, "[0-2]"):
        for s in S:
            k = ("회전" if TURN.search(str(s.get("inst"))) else "직진·기타", "위험" if s.get("risk") else "평상", "정지" if s["speed"] < 0.2 else "주행")
            c = float(s["theta"]) > 0; h1 = c and float(s.get("p_call", 0)) > 0.5
            a = C.setdefault(k, [0, 0, 0]); a[0] += 1; a[1] += c; a[2] += h1
    print("\n==", tag, "| 구간/위험/상태: 프레임 비중, 호출률 (헤드1 / 헤드2만)")
    tot = sum(v[0] for v in C.values())
    for k in sorted(C):
        n, c, h1 = C[k]
        print("  %-6s %-4s %-4s 비중 %4.1f%% | 호출 %5.1f%%  (헤드1 %5.1f%% / 헤드2만 %5.1f%%)" % (k[0], k[1], k[2], 100*n/tot, 100*c/n, 100*h1/n, 100*(c-h1)/n))
# 2. 타임라인
rid, run = os.environ.get("ROUTE", "50"), os.environ.get("RUN", "0")
fig, axes = plt.subplots(2, 1, figsize=(13, 4.6), sharex=True)
for ax, (tag, name) in zip(axes, [("L2ep1u2_short_learned", "Reproduced (learned)"), ("SG_short", "Single gate (Ours)")]):
    L = load(tag, run, rid)
    if not L: ax.set_title(name + ": no result"); continue
    r, S = L[0]; t = [s["t"] for s in S]
    for s in S:
        if s.get("risk"): ax.axvspan(s["t"] - 0.05, s["t"] + 0.05, ymin=0, ymax=0.7, color="#f6d2c4", lw=0)
        if TURN.search(str(s.get("inst"))): ax.axvspan(s["t"] - 0.05, s["t"] + 0.05, ymin=0.85, ymax=1.0, color="#cfcfcf", lw=0)
        if float(s["theta"]) > 0:
            h1 = float(s.get("p_call", 0)) > 0.5
            ax.vlines(s["t"], 0.05, 0.65, color="#2a78d6" if h1 else "#eb6834", lw=0.8)
    c = sum(float(s["theta"]) > 0 for s in S) / len(S)
    ax.set_yticks([]); ax.set_ylim(0, 1)
    ax.set_title("%s | call %.0f%% | RC %.1f | %s" % (name, 100*c, r["scores"]["score_route"], r["status"][:28]), loc="left", fontsize=11)
axes[-1].set_xlabel("time (s)")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#2a78d6", label="call (head 1: need)"), Patch(color="#eb6834", label="call (head 2 only: risk)"), Patch(color="#f6d2c4", label="risk"), Patch(color="#cfcfcf", label="turn / junction instruction")], loc="lower center", ncol=4, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 1))
os.makedirs("figs", exist_ok=True); fig.savefig("figs/sg_when_R%s_r%s.png" % (rid, run), dpi=180); print("\n저장: figs/sg_when_R%s_r%s.png" % (rid, run))

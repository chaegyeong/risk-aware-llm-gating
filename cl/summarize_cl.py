#!/usr/bin/env python
"""closed-loop 결과 요약: result.json(leaderboard) + steps_*.jsonl(에이전트 로그).
Usage: python cl/summarize_cl.py runs/cl/<name>_<job> [더 많은 폴더 ...]
"""
import glob
import json
import os
import sys

import numpy as np


def one(d):
    res = {}
    p = os.path.join(d, "result.json")
    if os.path.exists(p):
        j = json.load(open(p))
        recs = j.get("_checkpoint", {}).get("records", [])
        res["routes"] = len(recs)
        if recs:
            sc = [r.get("scores", {}) for r in recs]
            res["DS"] = np.mean([s.get("score_composed", 0) for s in sc])
            res["RC"] = np.mean([s.get("score_route", 0) for s in sc])
            res["IS"] = np.mean([s.get("score_penalty", 0) for s in sc])
            inf = {}
            for r in recs:
                for k, v in r.get("infractions", {}).items():
                    inf[k] = inf.get(k, 0) + len(v)
            res["infractions"] = {k: v for k, v in inf.items() if v}
            res["status"] = sorted({r.get("status", "?") for r in recs})
    steps = []
    for f in glob.glob(os.path.join(d, "steps_*.jsonl")):
        steps += [json.loads(l) for l in open(f) if l.strip()]
    if steps:
        steps = [s for s in steps if "theta" in s]   # unstuck 이벤트 줄 제외
        th = np.array([s["theta"] for s in steps])
        risk = np.array([s["ttc"] <= 3.0 for s in steps])
        res["steps"] = len(steps)
        res["call_rate"] = float(th.mean())
        res["call_rate_risk"] = float(th[risk].mean()) if risk.any() else None
        res["risk_frac"] = float(risk.mean())
        res["mean_speed"] = float(np.mean([s["speed"] for s in steps]))
    return res


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(f"== {d}")
        for k, v in one(d).items():
            print(f"  {k}: {round(v, 3) if isinstance(v, float) else v}")

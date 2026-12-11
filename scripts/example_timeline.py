"""한 회전 구간의 프레임 단위 채점 예시.  python scripts/example_timeline.py [청크번호 0..]  → 표 출력 + runs/figs_final/example_timeline.png"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from vlmgate.instr import TURN_IDS, INSTRUCTION_DICT
df = pd.read_parquet("runs/G_llm_veto/frames_val.parquet").sort_values(["chunk", "frame"]).reset_index(drop=True)
d = float(df.margin_d.iloc[0])
# 회전 구간이 있고 앞뒤가 넉넉한 청크 하나 고르기
cands = [c for c, g in df.groupby("chunk") if g.nav_id.isin(TURN_IDS).sum() > 30 and len(g) > 200]
c = cands[int(sys.argv[1]) if len(sys.argv) > 1 else 0]; g = df[df.chunk == c].reset_index(drop=True)
turn = g.nav_id.isin(TURN_IDS).values
end = np.where(turn[:-1] & ~turn[1:])[0][0]                     # 첫 회전 구간의 끝
s = g.iloc[max(0, end - 60): end + 25].copy()                   # 끝 기준 −12 s ~ +5 s (0.2 s/프레임)
s["t"] = (np.arange(len(s)) - min(60, end)) * 0.2
def verdict(r):
    if r.call > 0 and r.delta_value < 0: return "harmful call"
    if r.call > 0 and r.delta_value >= d: return "good call"
    if r.call > 0: return "wasted call"
    if r.delta_value >= d: return "missed"
    return "ok (no call)"
s["verdict"] = s.apply(verdict, axis=1)
s["instr"] = s.nav_id.map(lambda n: INSTRUCTION_DICT.get(int(n), [str(n)])[0][:28] if isinstance(INSTRUCTION_DICT.get(int(n)), list) else str(INSTRUCTION_DICT.get(int(n), n))[:28])
print(f"chunk {c}, d={d:.3f}\n")
print(s[["t", "instr", "speed", "call", "delta_value", "verdict"]].round(3).to_string(index=False))
print("\n판정 집계:", s.verdict.value_counts().to_dict())
fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
ax[0].bar(s.t, s.delta_value, width=0.18, color=np.where(s.delta_value < 0, "#eb6834", "#1baf7a")); ax[0].axhline(d, color="#8a8984", ls="--", lw=1)
ax[0].text(s.t.iloc[0], d, " d (call threshold)", fontsize=7.5, color="#52514e", va="bottom"); ax[0].set_ylabel("Δ_v (m)\nvalue of calling")
ax[1].step(s.t, s.call, where="mid", color="#2a78d6", lw=2); ax[1].set_ylim(-0.1, 1.2); ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["no call", "call"]); ax[1].set_xlabel("Seconds (0 = end of turn instruction)")
for a in ax:
    a.axvspan(s.t[s.nav_id.isin(TURN_IDS)].min(), 0, color="#2a78d6", alpha=0.07); a.grid(True, color="#e6e5e1", axis="y")
ax[0].set_title(f"Per-frame scoring around one turn ({c})", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("runs/figs_final/example_timeline.png", dpi=200); print("→ runs/figs_final/example_timeline.png")

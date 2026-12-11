"""미팅용 그림·표: 예산별 Δ 포획률 곡선, Δ_v 히스토그램, 사건 조건 정밀화 (notice 라벨 vs actors 재유도).

python -m vlmgate.figures --runs G_oracle,G_llm --out runs/figs
→ runs/figs/fig_capture_curve.png, fig_delta_hist.png, fig_event.png, event_table.csv, event_stats.json
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .instr import TURN_IDS
from .rule_gates import RULES

EV_PRE, EV_POST = 20, 30     # 사건 윈도우 (10 Hz 프레임): 트리거 2 s 전 ~ 3 s 후
SPAWN_D = 15.0               # actors 재유도: 첫 등장 거리 ≤ 15 m = 시나리오 스폰 (배경 액터는 50 m 부근에서 등장)
BUDGETS = [0.02, 0.05, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
NAMES = {"G_oracle": "instruction oracle", "G_llm": "TinyLlama-1.1B LoRA"}


def load(run):
    d = pd.read_parquet(f"runs/{run}/frames_val.parquet").sort_values(["chunk", "frame"]).reset_index(drop=True)
    d["turn"] = d["nav_id"].isin(TURN_IDS)
    d["dpos"] = np.clip(d["delta"].values, 0, None)
    return d


def capture_at(d, call):
    dp = d["dpos"].values
    return dp[call].sum() / max(dp.sum(), 1e-9)


def learned_curve(d):
    order = np.argsort(-d["theta_logit"].values)
    dp = d["dpos"].values[order]
    cum = np.cumsum(dp) / max(dp.sum(), 1e-9)
    n = len(d)
    return [(b, cum[max(int(round(b * n)) - 1, 0)]) for b in BUDGETS]


def rule_curves(d):
    out = {}
    for name, fn in RULES.items():
        out[name] = [(b, capture_at(d, fn(d, b))) for b in BUDGETS]
    return out


def fig_capture(runs, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, run in zip(axes, runs):
        d = load(run)
        rc = rule_curves(d)
        for name, style in [("oracle", dict(color="k", ls="--")), ("nav", dict(color="#55A868")),
                            ("ttc", dict(color="#C44E52")), ("fixed", dict(color="#8172B2")), ("random", dict(color="#937860"))]:
            xs, ys = zip(*rc[name]); ax.plot(xs, ys, marker=".", label=f"{name} rule" if name != "oracle" else "oracle (Δ-sorted)", **style)
        xs, ys = zip(*learned_curve(d)); ax.plot(xs, ys, marker="o", color="#4C72B0", lw=2.2, label="learned gate (θ threshold sweep)")
        b0 = d["call"].mean(); ax.axvline(b0, color="#4C72B0", ls=":", lw=1); ax.text(b0 + 0.005, 0.02, f"trained budget {b0:.0%}", fontsize=7, color="#4C72B0")
        ax.set_xlabel("call budget (fraction of frames)"); ax.set_title(f"slow path = {NAMES.get(run, run)}", fontsize=10)
        ax.set_xlim(0, 0.62); ax.set_ylim(0, 1); ax.grid(alpha=.3)
    axes[0].set_ylabel("share of positive LLM value captured  Σ Δ⁺(called) / Σ Δ⁺"); axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Criterion ①: does the gate find the frames where the LLM helps? (val+heldout)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_capture_curve.png"), dpi=200); plt.close(fig)


def derived_event_mask(d):
    """actors 재유도 사건창: new_actor_d ≤ SPAWN_D 인 프레임을 트리거로 ±(EV_PRE, EV_POST) 윈도우. 반환: (mask, t_since_trigger)"""
    mask = np.zeros(len(d), bool); tt = np.full(len(d), np.nan)
    for ch, idx in d.groupby("chunk", sort=False).indices.items():
        fr = d["frame"].values[idx]; nad = d["new_actor_d"].values[idx]
        trig = fr[np.isfinite(nad) & (nad <= SPAWN_D)]
        for f0 in trig:
            m = (fr >= f0 - EV_PRE) & (fr <= f0 + EV_POST)
            sel = idx[m]
            newer = np.isnan(tt[sel]) | (np.abs(fr[m] - f0) < np.abs(tt[sel]))
            mask[sel[newer]] = True; tt[sel[newer]] = (fr[m] - f0)[newer]
    return mask, tt


def event_stats(d, call, ev, tt, label):
    """사건창 vs 대조군(같은 chunk·nav_id, 사건창 밖) 활성률·Δ_v, 타이밍 3구간."""
    ev = np.asarray(ev, bool); tt = np.asarray(tt, float)
    keys = d.loc[ev, ["chunk", "nav_id"]].drop_duplicates()
    ctrl = (~ev) & np.asarray(d.set_index(["chunk", "nav_id"]).index.isin(pd.MultiIndex.from_frame(keys)))
    r = dict(label=label, n_event=int(ev.sum()), n_control=int(ctrl.sum()),
             act_event=float(call[ev].mean()) if ev.sum() else np.nan, act_control=float(call[ctrl].mean()) if ctrl.sum() else np.nan,
             delta_event=float(d.loc[ev, "delta"].mean()) if ev.sum() else np.nan, delta_control=float(d.loc[ctrl, "delta"].mean()) if ctrl.sum() else np.nan)
    for name, lo, hi in [("pre", -EV_PRE, -1), ("post_early", 0, 10), ("post_late", 11, EV_POST)]:
        m = ev & (tt >= lo) & (tt <= hi)
        r[f"act_{name}"] = float(call[m].mean()) if m.sum() else np.nan
        r[f"delta_{name}"] = float(d.loc[m, "delta"].mean()) if m.sum() else np.nan
    return r


def fig_events(runs, out):
    rows, panels = [], []
    for run in runs:
        d = load(run); call = d["call"].values > 0.5; budget = call.mean()
        ev_notice = (d["ev_t"].notna() & (d["ev_t"] >= -EV_PRE) & (d["ev_t"] <= EV_POST)).values
        ev_ped = ev_notice & d["ev_id"].isin(["ped", "bike"]).values
        ev_der, tt_der = derived_event_mask(d)
        sets = [("notice A-grade (ped/bike)", ev_ped, d["ev_t"].values), ("notice any", ev_notice, d["ev_t"].values),
                ("actors-derived spawn ≤15 m", ev_der, tt_der)]
        for name, ev, tt in sets:
            r = event_stats(d, call, ev, tt, name); r["run"] = run; r["gate"] = "learned"; r["budget"] = budget; rows.append(r)
            for rn, fn in RULES.items():
                if rn == "oracle": continue
                rr = event_stats(d, fn(d, budget), ev, tt, name); rr["run"] = run; rr["gate"] = rn; rr["budget"] = budget; rows.append(rr)
        panels.append((run, d, sets))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, "event_table.csv"), index=False)
    json.dump(rows, open(os.path.join(out, "event_stats.json"), "w"), indent=1, default=float)

    fig, axes = plt.subplots(1, len(runs), figsize=(5.6 * len(runs), 4), sharey=True); axes = np.atleast_1d(axes)
    gates = ["learned", "random", "fixed", "nav", "ttc"]
    for ax, run in zip(axes, runs):
        sub = t[(t.run == run) & (t.label == "actors-derived spawn ≤15 m")].set_index("gate").loc[gates]
        x = np.arange(len(gates)); w = 0.38
        ax.bar(x - w / 2, sub["act_event"], w, color="#C44E52", label="in event window (spawn ≤15 m, −2 s…+3 s)")
        ax.bar(x + w / 2, sub["act_control"], w, color="#8C8C8C", label="matched control (same chunk & instruction)")
        ax.set_xticks(x); ax.set_xticklabels(gates); ax.set_title(f"slow path = {NAMES.get(run, run)}  (budget {sub['budget'].iloc[0]:.0%})", fontsize=10)
        ax.grid(axis="y", alpha=.3)
        lr = sub.loc["learned"]
        ax.text(0.02, 0.95, f"forced-LLM value Δ_v: event {lr['delta_event']:.4f} vs control {lr['delta_control']:.4f}\n"
                            f"learned timing pre/early/late: {lr['act_pre']:.2f}/{lr['act_post_early']:.2f}/{lr['act_post_late']:.2f}",
                transform=ax.transAxes, fontsize=7.5, va="top", bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC"))
        ax.set_ylim(0, max(0.45, float(sub[["act_event", "act_control"]].values.max()) * 1.35))
    axes[0].set_ylabel("call rate"); axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Criterion ②: does the gate fire at sudden-event windows? (pedestrian/cyclist spawns, val+heldout)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_event.png"), dpi=200); plt.close(fig)
    return t


def fig_hist(runs, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.8), sharey=True); axes = np.atleast_1d(axes)
    for ax, run in zip(axes, runs):
        d = load(run); ev, _ = derived_event_mask(d)
        bins = np.linspace(-0.1, 0.5, 61)
        for m, name, c in [(~d["turn"].values & ~ev, "non-turn frames", "#8C8C8C"), (d["turn"].values & ~ev, "turn-instruction frames", "#4C72B0"),
                           (ev, "event windows (spawn ≤15 m)", "#C44E52")]:
            v = d["delta"].values[m]
            ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, density=True, histtype="step", lw=1.8, color=c,
                    label=f"{name}  (n={m.sum():,}, mean {v.mean():+.3f}, P(Δ>0.02)={np.mean(v > 0.02):.2f})")
        ax.axvline(0, color="k", lw=.6); ax.set_yscale("log"); ax.set_xlabel("frame value of the LLM  Δ_v = L(off) − L(on)  [m]")
        ax.set_title(f"slow path = {NAMES.get(run, run)}", fontsize=10); ax.legend(fontsize=6.5, loc="upper right"); ax.grid(alpha=.3)
    axes[0].set_ylabel("density (log)")
    fig.suptitle("Where is the LLM worth calling? Δ_v by frame type (val+heldout)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_delta_hist.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="G_oracle,G_llm")
    ap.add_argument("--out", default="runs/figs")
    args = ap.parse_args()
    runs = args.runs.split(","); os.makedirs(args.out, exist_ok=True)
    fig_capture(runs, args.out); print("fig_capture_curve.png")
    fig_hist(runs, args.out); print("fig_delta_hist.png")
    t = fig_events(runs, args.out); print("fig_event.png")
    pd.set_option("display.width", 220)
    cols = ["run", "label", "gate", "budget", "n_event", "act_event", "act_control", "delta_event", "delta_control", "act_pre", "act_post_early", "act_post_late"]
    print(t[cols].round(4).to_string(index=False))
    # 예산별 포획률 숫자도 출력 (슬라이드 표용)
    for run in runs:
        d = load(run); lc = dict(learned_curve(d)); rc = rule_curves(d)
        print(f"\n[{run}] capture @ budget:  " + "  ".join(f"{b:.0%}: learned {lc[b]:.2f} / nav {dict(rc['nav'])[b]:.2f} / ttc {dict(rc['ttc'])[b]:.2f} / random {dict(rc['random'])[b]:.2f} / oracle {dict(rc['oracle'])[b]:.2f}" for b in (0.05, 0.1, 0.2, 0.3)))


if __name__ == "__main__":
    main()

"""기준 ① (θ vs Δ), 기준 ② (사건 윈도우 활성·타이밍·강제 LLM Δ), Δ 포획률, 규칙 게이트 대조.

python -m vlmgate.metrics --table runs/gate_v1/frames_val.parquet [--misleading runs/gate_v1/frames_val_misleading.parquet] --out metrics.json
"""
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .rule_gates import RULES

EV_PRE, EV_POST = 20, 30


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def criterion1(df, d):
    """θ 가 Δ 를 예측하는가: Spearman(θ_logit, Δ), AUROC(θ → Δ > d/2)."""
    out = {}
    if len(df) < 30:
        return out
    rho, p = spearmanr(df["theta_logit"], df["delta"], nan_policy="omit")
    out["spearman_theta_delta"], out["spearman_p"] = _f(rho), _f(p)
    y = (df["delta"] > d / 2).astype(int)
    if 0 < y.sum() < len(y):
        out["auroc_theta_delta_gt_half_d"] = _f(roc_auc_score(y, df["theta_logit"]))
        out["auroc_pcall"] = _f(roc_auc_score(y, df["p_call"]))
    out["frac_delta_gt_half_d"] = _f(y.mean())
    out["call_rate"] = _f(df["call"].mean())
    out["mean_delta"] = _f(df["delta"].mean())
    out["mean_delta_called"] = _f(df.loc[df["call"] > 0, "delta"].mean())
    out["mean_delta_skipped"] = _f(df.loc[df["call"] == 0, "delta"].mean())
    return out


def capture(df, call, d):
    """Δ 포획률: 호출 프레임의 Σ max(Δ,0) / 전체 Σ max(Δ,0); Δ>d/2 프레임의 recall; 호출 시 평균 Δ."""
    dp = np.clip(df["delta"].values, 0, None)
    pos = df["delta"].values > d / 2
    return dict(capture_pos_delta=_f(dp[call].sum() / max(dp.sum(), 1e-9)),
                recall_delta_gt_half_d=_f(pos[call].sum() / max(pos.sum(), 1)),
                mean_delta_called=_f(df["delta"].values[call].mean() if call.any() else np.nan),
                call_rate=_f(call.mean()))


def event_window_stats(df, call):
    """사건 윈도우(ev_t ∈ [-EV_PRE, EV_POST]) vs 대조군(같은 청크, 같은 nav_id, 사건 없음) 활성률 + 타이밍."""
    ev = df["ev_t"].notna() & (df["ev_t"] >= -EV_PRE) & (df["ev_t"] <= EV_POST)
    res = {}
    for tag, sub in [("all", ev), ("ped", ev & (df["ev_id"] == "ped")), ("bike", ev & (df["ev_id"] == "bike")),
                     ("redveh", ev & df["ev_id"].isin(["redveh_left", "redveh_ahead"]))]:
        if sub.sum() == 0:
            continue
        # 대조군: 사건 윈도우 밖, 같은 (chunk, nav_id) 조합
        keys = df.loc[sub, ["chunk", "nav_id"]].drop_duplicates()
        ctrl = (~ev) & df.set_index(["chunk", "nav_id"]).index.isin(pd.MultiIndex.from_frame(keys))
        r = dict(n_event_frames=int(sub.sum()), n_control_frames=int(ctrl.sum()),
                 act_event=_f(call[sub.values].mean()), act_control=_f(call[ctrl.values].mean() if ctrl.sum() else np.nan),
                 delta_event=_f(df.loc[sub, "delta"].mean()), delta_control=_f(df.loc[ctrl, "delta"].mean() if ctrl.sum() else np.nan),
                 delta_nomem_event=_f(df.loc[sub, "delta_nomem"].mean()) if "delta_nomem" in df else None)
        # 타이밍: 트리거 전 / 직후(0~1 s) / 이후(1~3 s)
        t = df["ev_t"]
        for name, lo, hi in [("pre", -EV_PRE, -1), ("post_early", 0, 10), ("post_late", 11, EV_POST)]:
            m = sub & (t >= lo) & (t <= hi)
            r[f"act_{name}"] = _f(call[m.values].mean() if m.sum() else np.nan)
            r[f"delta_{name}"] = _f(df.loc[m, "delta"].mean() if m.sum() else np.nan)
        res[tag] = r
    # Δ–TTC 상관 (보행자 TTC 가 있는 프레임)
    m = df["ttc_walker"].notna() if "ttc_walker" in df else pd.Series(False, index=df.index)
    if m.sum() > 30:
        rho, _ = spearmanr(df.loc[m, "ttc_walker"], df.loc[m, "delta"])
        res["spearman_ttc_walker_delta"] = _f(rho)
        rho2, _ = spearmanr(df.loc[m, "ttc_walker"], df.loc[m, "theta_logit"])
        res["spearman_ttc_walker_theta"] = _f(rho2)
    # measurements 플래그 기반 (라벨 정밀도 낮은 notice 와 별개로)
    for flag in ("ped_present", "bike_present", "jveh_present", "should_brake"):
        if flag in df:
            f = df[flag].fillna(0).values > 0
            if f.sum() > 0 and (~f).sum() > 0:
                res[f"act_{flag}"] = _f(call[f].mean()); res[f"act_not_{flag}"] = _f(call[~f].mean())
                res[f"delta_{flag}"] = _f(df["delta"].values[f].mean()); res[f"delta_not_{flag}"] = _f(df["delta"].values[~f].mean())
    return res


def mode_table(df):
    return {m: _f(df[f"L_out_{m}"].mean()) for m in ("fast", "learned", "llm") if f"L_out_{m}" in df}


def evaluate(df, d, label):
    df = df.sort_values(["chunk", "frame"]).reset_index(drop=True)
    call = df["call"].values > 0.5
    budget = float(call.mean())
    rep = dict(label=label, n_frames=int(len(df)), margin_d=_f(d), call_rate=budget, L_out_by_mode=mode_table(df))
    rep["criterion1"] = criterion1(df, d)
    rep["criterion2_learned"] = event_window_stats(df, call)
    rep["capture"] = {"learned": capture(df, call, d)}
    rep["event_by_gate"] = {"learned": {k: v.get("act_event") for k, v in rep["criterion2_learned"].items() if isinstance(v, dict)}}
    for name, fn in RULES.items():
        c = fn(df, budget)
        rep["capture"][name] = capture(df, c, d)
        rep["event_by_gate"][name] = {k: v.get("act_event") for k, v in event_window_stats(df, c).items() if isinstance(v, dict)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--misleading", default=None, help="frames_val_misleading.parquet")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    df = pd.read_parquet(args.table)
    d = float(df["margin_d"].iloc[0]) if "margin_d" in df else 0.3
    reps = {"all": evaluate(df, d, "all")}
    for s in sorted(df["split"].dropna().unique()):
        reps[f"split_{s}"] = evaluate(df[df["split"] == s], d, f"split={s}")
    if args.misleading:
        dm = pd.read_parquet(args.misleading)
        reps["misleading"] = evaluate(dm, d, "misleading instruction")
        # 같은 프레임의 정상 vs 오도 지시문 비교
        j = df.merge(dm, on=["chunk", "frame"], suffixes=("", "_mis"))
        reps["misleading"]["paired"] = dict(n=int(len(j)),
            call_rate_normal=_f(j["call"].mean()), call_rate_mis=_f(j["call_mis"].mean()),
            delta_normal=_f(j["delta"].mean()), delta_mis=_f(j["delta_mis"].mean()),
            L_out_llm_normal=_f(j["L_out_llm"].mean()), L_out_llm_mis=_f(j["L_out_llm_mis"].mean()),
            L_out_fast_normal=_f(j["L_out_fast"].mean()), L_out_fast_mis=_f(j["L_out_fast_mis"].mean()),
            spearman_theta_normal_vs_mis=_f(spearmanr(j["theta_logit"], j["theta_logit_mis"])[0]))
    out = args.out or args.table.replace(".parquet", "_metrics.json")
    json.dump(reps, open(out, "w"), indent=1)
    # 요약 출력
    for k, r in reps.items():
        c1 = r["criterion1"]; c2 = r["criterion2_learned"].get("all", {})
        print(f"\n== {k} ({r['n_frames']:,} frames, call {r['call_rate']:.3f}, d={r['margin_d']}) ==")
        print(f"  L_out fast/learned/llm: {r['L_out_by_mode']}")
        print(f"  ① Spearman(θ,Δ) {c1.get('spearman_theta_delta')}, AUROC {c1.get('auroc_theta_delta_gt_half_d')}, "
              f"P(Δ>d/2) {c1.get('frac_delta_gt_half_d')}, Δ called/skipped {c1.get('mean_delta_called')}/{c1.get('mean_delta_skipped')}")
        if c2:
            print(f"  ② 사건창 활성 {c2.get('act_event')} vs 대조 {c2.get('act_control')} | pre/early/late "
                  f"{c2.get('act_pre')}/{c2.get('act_post_early')}/{c2.get('act_post_late')} | 강제 LLM Δ 사건 {c2.get('delta_event')} vs 대조 {c2.get('delta_control')}")
        print("  Δ 포획률: " + ", ".join(f"{g} {v['capture_pos_delta']:.3f}" for g, v in r["capture"].items() if v['capture_pos_delta'] is not None))
        print("  사건창 활성률: " + ", ".join(f"{g} {v.get('all')}" for g, v in r["event_by_gate"].items()))
    print("→", out)


if __name__ == "__main__":
    main()

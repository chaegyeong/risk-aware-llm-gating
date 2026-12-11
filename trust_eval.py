#!/usr/bin/env python
"""Step 2 + 3: 게이트 신호의 사건(Q3)·유용성(U) 관계 — 신뢰구간, 동등성, 추가 정보 probe.

GPU 불필요. python3.8 / pandas / numpy / scikit-learn.

라벨 정의
  사건 onset : new_actor_d <= --appear-d (첫 등장), 청크 내 --merge-s 초 이내는 한 사건으로 병합
  Q3 양성   : onset ~ onset + --post-s 초 구간 프레임
  Q3 음성 후보: 어떤 onset 에서도 ±--buffer-s 초 밖 AND 보행자 ≤ --neg-walker-d m 없음
               AND 차량 TTC ≤ --neg-ttc s 없음   (그 외 프레임은 '미확인'으로 제외)
               → 이 음성은 '로그 기준 후보'일 뿐 검증된 음성이 아님. 표본 점검 필요.
  U          : delta_value > 0  (fast 대비 slow 경로의 손실 개선, Q1b 절대 오차와 구분)

분석
  2a. 사건 vs 매칭 대조: 호출률·p_call·Δ_v 의 사건 단위 paired 차이,
      청크 클러스터 bootstrap 95 % CI, Δ_v 는 TOST(90 % CI ⊂ ±ε) 로 동등성 판정
      시간 구간(pre / post)·청크 길이·split 별 분해
  2b. raw p_call 의 판별력: Q3(양성 vs 음성 후보), U — AUROC/AUPRC + 청크 bootstrap CI
  3.  probe (로지스틱, 청크 GroupKFold OOF, 동일 모델·동일 C):
        S        : 상태 (속도, 교차로, command, 내비 활성, 조명, 강수)
        S+UNC    : + output uncertainty (기본 dis, dis_far — slow 경로 계산이 필요하므로
                   '게이트 결정 이전에 쓸 수 없는' 강한 baseline 임에 주의)
        S+UNC+R  : + routing 신호 (theta_logit)
        R        : routing 신호 단독
      target Q3 / U 각각, (S+UNC+R) − (S+UNC) 의 AUROC·AUPRC 차이를 청크 paired bootstrap CI 로 보고

Usage
  python trust_eval.py \
      --frames runs/G_llm_ext/frames_val.parquet \
      --unc-frames runs/G_llm_veto/frames_val.parquet \
      --out runs/trust_eval
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

CHUNK_RE = re.compile(r"routes_town(\d+)(?:hd)?_(tiny|short|long)_w(\d+)_", re.I)
NIGHT = set(range(14, 21))
RAIN = {6, 7, 10, 11, 12, 13, 20}          # 0~13, 20 기준. 14~19 강수는 미확인 → 'unk'
WET = {4, 5, 8, 9}


# ----------------------------------------------------------------- metrics
def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-s, kind="mergesort")
    yt = y[o]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    return float((prec * yt).sum() / yt.sum())


def cluster_boot(groups, stat_fn, n_boot, seed):
    """groups: 클러스터 id 배열(프레임 또는 사건 단위). stat_fn(idx) -> float."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        v = stat_fn(idx)
        if np.isfinite(v):
            out.append(v)
    return np.array(out)


def boot_auc(groups, y, scores, n_boot, seed, n_bins=2000):
    """청크 클러스터 bootstrap 으로 AUROC·AUPRC 분포를 빠르게 계산 (점수 분위 히스토그램 방식).
    scores: 점수 배열 리스트. 같은 bootstrap 표본(W)을 공유하므로 모델 간 차이의 CI 도 구할 수 있다.
    반환: [(auroc_boot, auprc_boot), ...] (각 길이 n_boot)"""
    y = np.asarray(y, bool)
    ug, gi = np.unique(groups, return_inverse=True)
    G = len(ug)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, G))
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, G, G), minlength=G)
    out = []
    for s in scores:
        s = np.asarray(s, float)
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
        bi = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 1)
        nb = len(edges)
        P = np.zeros((G, nb)); N = np.zeros((G, nb))
        np.add.at(P, (gi[y], bi[y]), 1)
        np.add.at(N, (gi[~y], bi[~y]), 1)
        Pb, Nb = W @ P, W @ N                        # (B, nb) 낮은 점수 → 높은 점수
        tp, tn = Pb.sum(1), Nb.sum(1)
        below = np.cumsum(Nb, 1) - Nb
        au = (Pb * (below + 0.5 * Nb)).sum(1) / np.maximum(tp * tn, 1e-12)
        Pr, Nr = Pb[:, ::-1], Nb[:, ::-1]            # 높은 점수부터
        ctp, cfp = np.cumsum(Pr, 1), np.cumsum(Nr, 1)
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        ap = (Pr * prec).sum(1) / np.maximum(tp, 1e-12)
        ok = (tp > 0) & (tn > 0)
        out.append((au[ok], ap[ok]))
    return out


def ci(arr, lo=2.5, hi=97.5):
    if len(arr) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(arr, lo)), float(np.percentile(arr, hi)))


def fmt(x, d=4):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def md(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(fmt(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------- data
def load(a):
    parts = []
    for p in a.frames:
        d = pd.read_parquet(p)
        d["__src"] = p
        parts.append(d)
    f = pd.concat(parts, ignore_index=True)
    dup = f.duplicated(["chunk", "frame"]).sum()
    if dup:
        print(f"[warn] 여러 --frames 사이 중복 (chunk, frame) {dup}행 → 앞 파일 기준으로 제거")
        f = f.drop_duplicates(["chunk", "frame"])
    ucols_all = a.unc_cols.split(",")
    if a.unc_frames:
        # unc 파일의 값으로 '비어 있는' unc 열만 채운다 (이미 값이 있는 행은 유지)
        u = pd.read_parquet(a.unc_frames)
        ucols = [c for c in ucols_all if c in u.columns]
        miss = [c for c in ucols_all if c not in u.columns]
        if miss:
            print(f"[warn] unc 파일에 없는 열: {miss}")
        u = u[["chunk", "frame", "p_call"] + ucols].rename(
            columns=dict({"p_call": "p_call_unc"}, **{c: c + "__u" for c in ucols}))
        f = f.merge(u, on=["chunk", "frame"], how="left")
        hit = f["p_call_unc"].notna()
        d = (f.loc[hit, "p_call"] - f.loc[hit, "p_call_unc"]).abs()
        print(f"[check] unc 파일과 겹친 {int(hit.sum())}행의 p_call 최대 차이 {d.max() if len(d) else float('nan'):.2e} "
              f"(0 이 아니면 게이트 출력이 다른 실행임 → 병합 해석 주의)")
        for c in ucols:
            f[c] = f[c].combine_first(f[c + "__u"]) if c in f.columns else f[c + "__u"]
            f = f.drop(columns=[c + "__u"])
        f = f.drop(columns=["p_call_unc"])
    for c in ucols_all:
        if c in f.columns and f[c].isna().any():
            print(f"[warn] unc 열 {c}: 결측 {int(f[c].isna().sum())}행 (probe 에서 중앙값 대체됨 → 결측 비율 확인)")
    if a.skip_start_s > 0:
        n0 = len(f)
        f = f[f["frame"] >= a.skip_start_s * a.fps]
        print(f"[skip-start] 청크 시작 {a.skip_start_s}s 제외: {n0} → {len(f)} 프레임")
    f = f.copy()
    f["cluster"] = f["chunk"]
    if a.cluster_map:
        cm = pd.read_csv(a.cluster_map)
        f["cluster"] = f["chunk"].map(dict(zip(cm["chunk"], cm["route_key"]))).fillna(f["chunk"])
        print(f"[cluster] 청크 {f.chunk.nunique()}개 → 경로 클러스터 {f.cluster.nunique()}개")
    m = f["chunk"].str.extract(CHUNK_RE)
    f["length"] = m[1].str.lower()
    w = f["weather"].astype(int)
    f["light"] = np.where(w.isin(NIGHT), "night", np.where(w % 2 == 1, "sunset", "noon"))
    f["precip"] = np.where(w.isin(RAIN), "rain", np.where(w.isin(WET), "wet",
                           np.where(w.between(14, 19), "unk", "dry")))
    return f.sort_values(["chunk", "frame"]).reset_index(drop=True)


def build_labels(f, a):
    fps = a.fps
    if getattr(a, "events_csv", None):
        return build_labels_ext(f, a)
    on = f[f["new_actor_d"] <= a.appear_d][["chunk", "frame"]]
    events = []
    for ch, g in on.groupby("chunk"):
        last = None
        for fr in g["frame"].values:
            if last is None or fr - last > a.merge_s * fps:
                events.append((ch, int(fr)))
            last = fr
    ev = pd.DataFrame(events, columns=["chunk", "onset"])
    ev["event_id"] = np.arange(len(ev))
    # 사건 종류: onset -0.5~+1 s 안에 보행자가 appear_d+5 m 이내면 walker, 아니면 vehicle
    #   (new_actor_d 는 액터 종류를 담지 않으므로 d_walker 로 근사)
    et = []
    idx_by_chunk = f.groupby("chunk").indices
    for r in ev.itertuples():
        idx = idx_by_chunk[r.chunk]
        rel = (f["frame"].values[idx] - r.onset) / fps
        near = idx[(rel >= -0.5) & (rel <= 1.0)]
        dw = f["d_walker"].values[near] if "d_walker" in f.columns else np.array([np.nan])
        et.append("walker" if np.nanmin(np.append(dw, np.inf)) <= a.appear_d + 5 else "vehicle")
    ev["etype"] = et

    # 엄격 라벨: onset~+post_s 안에 TTC(보행자·차량 중 작은 값) ≤ strict_ttc 인 사건만 '위험 사건'으로 인정
    ev["keep"] = True
    if a.strict_ttc is not None:
        tt = np.fmin(f["ttc_walker"].values if "ttc_walker" in f else np.full(len(f), np.nan),
                     f["ttc_vehicle"].values if "ttc_vehicle" in f else np.full(len(f), np.nan))
        keep = []
        for r in ev.itertuples():
            idx = idx_by_chunk[r.chunk]
            rel = (f["frame"].values[idx] - r.onset) / fps
            w = tt[idx[(rel >= 0) & (rel <= a.post_s)]]
            keep.append(bool(np.any(w <= a.strict_ttc)))
        ev["keep"] = keep
        print(f"[strict] TTC ≤ {a.strict_ttc}s 사건 {int(ev.keep.sum())}/{len(ev)} 유지 "
              f"(나머지는 양성에서 빼고 음성에서도 제외 = 미확인)")

    f["q3"] = 0            # 1 양성, 0 음성 후보, -1 미확인
    f["ev_rel_s"] = np.nan
    f["event_id"] = -1
    near = np.zeros(len(f), bool)
    pos_chunks = f.groupby("chunk").indices
    for r in ev.itertuples():
        idx = pos_chunks[r.chunk]
        rel = (f["frame"].values[idx] - r.onset) / fps
        near[idx[np.abs(rel) <= a.buffer_s]] = True     # 버린 사건 주변도 음성에서 제외
        if not r.keep:
            continue
        win = (rel >= -a.pre_s) & (rel <= a.post_s)
        # 가장 가까운 사건으로 상대 시간 기록
        cur = f["ev_rel_s"].values[idx]
        upd = win & (np.isnan(cur) | (np.abs(rel) < np.abs(cur)))
        f.loc[f.index[idx[upd]], "ev_rel_s"] = rel[upd]
        f.loc[f.index[idx[upd]], "event_id"] = r.event_id
    ev = ev[ev["keep"]].reset_index(drop=True)
    pos = f["ev_rel_s"].between(0, a.post_s)
    walker = f["d_walker"].fillna(np.inf) <= a.neg_walker_d
    ttc = f["ttc_vehicle"].fillna(np.inf) <= a.neg_ttc
    neg = ~near & ~walker & ~ttc
    f["q3"] = np.where(pos, 1, np.where(neg, 0, -1))
    f["u"] = (f["delta_value"] > 0).astype(int)
    f["speed_bin"] = pd.cut(f["speed"], [-1, 0.5, 3, 6, 100], labels=["stop", "slow", "mid", "fast"]).astype(str)
    return f, ev


def build_labels_ext(f, a):
    """derive_events.py 의 events.csv 를 사건으로 사용 (etype: walker/two_wheeler/car_junction/car_other/lead_brake)."""
    fps = a.fps
    ev = pd.read_csv(a.events_csv).drop(columns=["split"], errors="ignore")
    ev = ev[ev["chunk"].isin(set(f["chunk"]))].sort_values(["chunk", "onset"]).reset_index(drop=True)
    if a.etypes:
        ev = ev[ev["etype"].isin(a.etypes.split(","))].reset_index(drop=True)
    ev["event_id"] = np.arange(len(ev))
    ev["keep"] = ev["strict"].astype(bool) if a.strict_ttc is not None else True
    print(f"[events-csv] {len(ev)}개 사용 (유지 {int(ev.keep.sum())}): " + str(ev.groupby("etype").size().to_dict()))
    f["q3"] = 0; f["ev_rel_s"] = np.nan; f["event_id"] = -1
    near = np.zeros(len(f), bool)
    idx_by = f.groupby("chunk").indices
    for r in ev.itertuples():
        idx = idx_by[r.chunk]
        rel = (f["frame"].values[idx] - r.onset) / fps
        near[idx[np.abs(rel) <= a.buffer_s]] = True
        if not r.keep:
            continue
        win = (rel >= -a.pre_s) & (rel <= a.post_s)
        cur = f["ev_rel_s"].values[idx]
        upd = win & (np.isnan(cur) | (np.abs(rel) < np.abs(cur)))
        f.loc[f.index[idx[upd]], "ev_rel_s"] = rel[upd]
        f.loc[f.index[idx[upd]], "event_id"] = r.event_id
    # events.csv 에 없는 첫 등장(15 m 초과 등)도 음성에서는 제외하지 않음 — 음성 = 모든 사건 ±buffer 밖
    ev = ev[ev["keep"]].reset_index(drop=True)
    pos = f["ev_rel_s"].between(0, a.post_s)
    walker = f["d_walker"].fillna(np.inf) <= a.neg_walker_d
    ttc = f["ttc_vehicle"].fillna(np.inf) <= a.neg_ttc
    neg = ~near & ~walker & ~ttc
    f["q3"] = np.where(pos, 1, np.where(neg, 0, -1))
    f["u"] = (f["delta_value"] > 0).astype(int)
    f["speed_bin"] = pd.cut(f["speed"], [-1, 0.5, 3, 6, 100], labels=["stop", "slow", "mid", "fast"]).astype(str)
    return f, ev


# ----------------------------------------------------------------- 2a
def matched_diff(f, ev, a, window, strata_cols):
    et_map = dict(zip(ev["event_id"], ev["etype"])) if "etype" in ev else {}
    lo, hi = window
    # 매칭 변수가 1개여도 MultiIndex/튜플 키가 되도록 상수 열 추가
    f = f.assign(_all=0)
    strata_cols = list(strata_cols) + ["_all"]
    ctrl_pool = f[f["q3"] == 0]
    ctrl_mean = ctrl_pool.groupby(strata_cols)[["call", "p_call", "delta_value"]].mean()
    ctrl_n = ctrl_pool.groupby(strata_cols).size()
    rows = []
    wf = f[f["ev_rel_s"].between(lo, hi)]
    for eid, g in wf.groupby("event_id"):
        key = g[strata_cols].apply(tuple, axis=1)
        ok = key.isin(ctrl_n[ctrl_n >= a.min_ctrl].index)
        if ok.sum() == 0:
            continue
        g = g[ok.values]; key = key[ok.values]
        c = ctrl_mean.loc[list(key)].values
        rows.append({"event_id": eid, "etype": et_map.get(eid, "?"), "chunk": g["chunk"].iloc[0], "cluster": g["cluster"].iloc[0], "split": g["split"].iloc[0],
                     "length": g["length"].iloc[0], "n": len(g),
                     "d_call": float((g["call"].values - c[:, 0]).mean()),
                     "d_pcall": float((g["p_call"].values - c[:, 1]).mean()),
                     "d_dv": float((g["delta_value"].values - c[:, 2]).mean()),
                     "ev_call": float(g["call"].mean()), "ev_dv": float(g["delta_value"].mean())})
    return pd.DataFrame(rows)


def summarize_diff(d, a, label):
    if len(d) == 0:
        return {"window": label, "events": 0}
    grp = d["cluster"].values
    out = {"window": label, "events": len(d), "chunks": d["cluster"].nunique()}
    for col in ["d_call", "d_pcall", "d_dv"]:
        vals = d[col].values
        bs = cluster_boot(grp, lambda i: vals[i].mean(), a.n_boot, a.seed)
        out[col] = float(vals.mean())
        out[col + "_lo"], out[col + "_hi"] = ci(bs)
        if col == "d_dv":
            l90, h90 = ci(bs, 5, 95)
            out["dv_90lo"], out["dv_90hi"] = l90, h90
            if out["chunks"] < 5:
                out["dv_verdict"] = "표본 부족(청크<5)"
            elif l90 > -a.eps and h90 < a.eps:
                out["dv_verdict"] = f"동등(±{a.eps})"
            elif out[col + "_lo"] > 0 or out[col + "_hi"] < 0:
                out["dv_verdict"] = "차이 있음"
            else:
                out["dv_verdict"] = "판정 불가(CI 넓음)"
    return out


# ----------------------------------------------------------------- 2b / 3
def disc(f, y, s, a):
    grp = f["cluster"].values
    yv, sv = y.values.astype(bool), s.values.astype(float)
    res = {"n": int(len(yv)), "pos": int(yv.sum()), "base_rate": float(yv.mean()),
           "AUROC": auroc(yv, sv), "AUPRC": auprc(yv, sv)}
    (b1, b2), = boot_auc(grp, yv, [sv], a.n_boot, a.seed)
    res["AUROC_lo"], res["AUROC_hi"] = ci(b1)
    res["AUPRC_lo"], res["AUPRC_hi"] = ci(b2)
    return res


def state_matrix(f):
    X = pd.DataFrame({"speed": f["speed"].fillna(0), "is_junction": f["is_junction"],
                      "nav_active": (f["nav_id"] >= 0).astype(int)})
    X = X.join(pd.get_dummies(f["command"].astype(str), prefix="cmd"))
    X = X.join(pd.get_dummies(f["light"], prefix="light"))
    X = X.join(pd.get_dummies(f["precip"], prefix="precip"))
    return X.astype(float)


def oof_probe(X, y, groups, a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.full(len(y), np.nan)
    k = min(a.folds, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if y[tr].min() == y[tr].max():
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=2000))
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def probe_block(f, target, unc_cols, a):
    d = f.copy()
    if target == "q3":
        d = d[d["q3"] >= 0]
        y = (d["q3"] == 1).values.astype(int)
    else:
        y = d["u"].values.astype(int)
    S = state_matrix(d)
    unc = d[unc_cols].astype(float) if unc_cols else pd.DataFrame(index=d.index)
    unc = unc.fillna(unc.median())
    R = d[["theta_logit"]].astype(float)
    sets = {"S": S, "S+UNC": S.join(unc), "S+UNC+R": S.join(unc).join(R), "R": R}
    groups = d["cluster"].values
    preds = {k: oof_probe(v.values, y, groups, a) for k, v in sets.items()}
    ok = np.all([np.isfinite(p) for p in preds.values()], axis=0)
    yv = y[ok].astype(bool); g = groups[ok]
    rows = []
    keys = list(preds)
    boots = dict(zip(keys, boot_auc(g, yv, [preds[k][ok] for k in keys], a.n_boot, a.seed)))
    for k, p in preds.items():
        pv = p[ok]
        b1, b2 = boots[k]
        rows.append({"target": target, "features": k, "n": int(ok.sum()), "pos": int(yv.sum()),
                     "AUROC": auroc(yv, pv), "AUROC_lo": ci(b1)[0], "AUROC_hi": ci(b1)[1],
                     "AUPRC": auprc(yv, pv), "AUPRC_lo": ci(b2)[0], "AUPRC_hi": ci(b2)[1]})
    p1, p2 = preds["S+UNC"][ok], preds["S+UNC+R"][ok]
    n_ = min(len(boots["S+UNC"][0]), len(boots["S+UNC+R"][0]))
    dr = boots["S+UNC+R"][0][:n_] - boots["S+UNC"][0][:n_]
    dp = boots["S+UNC+R"][1][:n_] - boots["S+UNC"][1][:n_]
    gain = {"target": target,
            "dAUROC": auroc(yv, p2) - auroc(yv, p1), "dAUROC_lo": ci(dr)[0], "dAUROC_hi": ci(dr)[1],
            "dAUPRC": auprc(yv, p2) - auprc(yv, p1), "dAUPRC_lo": ci(dp)[0], "dAUPRC_hi": ci(dp)[1]}
    lo = gain["dAUROC_lo"]
    gain["verdict"] = ("R 추가 정보 확인" if lo > 0 else
                       "추가 정보 확인되지 않음(없음을 입증한 것은 아님)")
    return pd.DataFrame(rows), gain


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, nargs="+", help="여러 parquet 가능 (예: 기존 + 확대분)")
    ap.add_argument("--unc-frames", help="output uncertainty 열이 있는 parquet (chunk, frame 으로 병합)")
    ap.add_argument("--unc-cols", default="dis,dis_far")
    ap.add_argument("--out", default="runs/trust_eval")
    ap.add_argument("--fps", type=float, default=10.0, help="frame 번호의 초당 프레임 수")
    ap.add_argument("--appear-d", type=float, default=15.0)
    ap.add_argument("--merge-s", type=float, default=3.0)
    ap.add_argument("--pre-s", type=float, default=3.0)
    ap.add_argument("--post-s", type=float, default=3.0)
    ap.add_argument("--buffer-s", type=float, default=5.0)
    ap.add_argument("--neg-walker-d", type=float, default=15.0)
    ap.add_argument("--neg-ttc", type=float, default=4.0)
    ap.add_argument("--eps", type=float, default=0.005, help="Δ_v 동등성 한계 (m). 사전에 정하고 바꾸지 말 것")
    ap.add_argument("--min-ctrl", type=int, default=20, help="매칭 칸의 최소 대조 프레임 수")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strata", default="split,length,command,is_junction,speed_bin",
                    help="2a 매칭 변수 (쉼표 구분). speed_bin 은 사건 후 감속(매개변수)을 흡수할 수 있음")
    ap.add_argument("--strict-ttc", type=float, default=None,
                    help="지정 시 onset 후 post_s 안에 TTC ≤ 이 값(초)인 사건만 양성으로 사용")
    ap.add_argument("--events-csv", help="derive_events.py 출력 사용 (사건 종류 확장)")
    ap.add_argument("--skip-start-s", type=float, default=0.0, help="각 청크 시작 N 초 프레임을 분석에서 제외 (첫 프레임 과노출·메모리 초기화)")
    ap.add_argument("--cluster-map", help="chunk→route_key CSV (derive_events 출력). 같은 경로 청크를 한 클러스터로 bootstrap")
    ap.add_argument("--etypes", default="", help="--events-csv 에서 쓸 사건 종류 (쉼표). 비우면 전부")
    ap.add_argument("--skip-probe", action="store_true", help="3단계 probe 생략 (민감도 분석용)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    f = load(a)
    f, ev = build_labels(f, a)
    unc_cols = [c for c in a.unc_cols.split(",") if c in f.columns]
    rep = ["# 게이트 신호 신뢰성 평가 (2·3단계)", "",
           f"- 프레임 {len(f)}, 청크 {f.chunk.nunique()}, 사건 {len(ev)} (first-appear ≤ {a.appear_d} m, 병합 {a.merge_s}s)",
           f"- Q3 라벨: 양성 {int((f.q3==1).sum())} / 음성 후보 {int((f.q3==0).sum())} / 미확인 {int((f.q3==-1).sum())}",
           f"- U(Δ_v>0) 비율 {f.u.mean():.3f}, output uncertainty 열: {unc_cols or '없음'}",
           "- 음성은 로그 기준 후보이며 검증된 음성이 아님. 신뢰구간은 청크 클러스터 bootstrap.", ""]
    rep += ["사건 분포 (split × 청크 길이 × 사건 종류)", "",
            md(ev.merge(f[["chunk", "split", "length"]].drop_duplicates("chunk"), on="chunk")
                 .groupby(["split", "length", "etype"]).size().reset_index(name="events")), ""]

    # 2a
    strata = [c for c in a.strata.split(",") if c]
    rows = []
    for label, win in [("pre (-3~0s)", (-a.pre_s, -1e-9)), ("post (0~3s)", (0, a.post_s)),
                       ("post early (0~1s)", (0, 1)), ("post late (1~3s)", (1 + 1e-9, a.post_s))]:
        d = matched_diff(f, ev, a, win, strata)
        d.to_csv(os.path.join(a.out, "2a_events_" + re.sub(r"\W+", "_", label).strip("_") + ".csv"), index=False)
        rows.append(summarize_diff(d, a, label))
        if label.startswith("post (0") and len(d):
            if "etype" in d:
                d["split_etype"] = d["split"] + "/" + d["etype"]
            for key in ["length", "split", "etype", "split_etype"]:
                if key not in d:
                    continue
                for v, dd in d.groupby(key):
                    rows.append(summarize_diff(dd, a, f"post | {key}={v}"))
    t2a = pd.DataFrame(rows)
    t2a.to_csv(os.path.join(a.out, "2a_matched.csv"), index=False)
    show = [c for c in ["window", "events", "chunks", "d_call", "d_call_lo", "d_call_hi",
                        "d_dv", "d_dv_lo", "d_dv_hi", "dv_90lo", "dv_90hi", "dv_verdict"] if c in t2a]
    rep += ["## 2a. 사건 vs 매칭 대조 (사건 단위 paired 차이)", "",
            f"매칭 칸: {strata}, 칸당 대조 ≥ {a.min_ctrl}. d_call = 호출률 차, d_dv = Δ_v 차 (사건 − 대조).",
            f"Δ_v 동등성: 90 % CI 가 ±{a.eps} 안이면 '동등'.", "", md(t2a[show]), ""]

    # 2b
    rows = []
    q = f[f.q3 >= 0]
    for split in ["all"] + sorted(f.split.unique()):
        qq = q if split == "all" else q[q.split == split]
        if (qq.q3 == 1).sum() >= 5:
            r = disc(qq, qq.q3 == 1, qq.p_call, a); r.update(target="Q3", split=split); rows.append(r)
        ff = f if split == "all" else f[f.split == split]
        r = disc(ff, ff.u == 1, ff.p_call, a); r.update(target="U", split=split); rows.append(r)
    t2b = pd.DataFrame(rows)[["target", "split", "n", "pos", "base_rate", "AUROC", "AUROC_lo", "AUROC_hi",
                              "AUPRC", "AUPRC_lo", "AUPRC_hi"]]
    t2b.to_csv(os.path.join(a.out, "2b_raw_pcall.csv"), index=False)
    rep += ["## 2b. raw p_call 판별력", "", "AUPRC 는 base_rate 와 함께 읽을 것.", "", md(t2b), ""]

    # 3
    try:
        if a.skip_probe:
            raise ImportError("skip")
        tabs, gains = [], []
        for tgt in ["q3", "u"]:
            t, g = probe_block(f, tgt, unc_cols, a)
            tabs.append(t); gains.append(g)
        t3 = pd.concat(tabs); g3 = pd.DataFrame(gains)
        t3.to_csv(os.path.join(a.out, "3_probe.csv"), index=False)
        g3.to_csv(os.path.join(a.out, "3_gain.csv"), index=False)
        rep += ["## 3. 추가 정보 probe (로지스틱, 청크 GroupKFold OOF)", "",
                f"UNC = {unc_cols} — slow 경로 출력이 필요하므로 게이트 결정 이전에는 쓸 수 없는 강한 baseline.",
                "S 에는 행위자 정보(보행자·차량 거리·존재)를 넣지 않음 (Q3 라벨 누출 방지).", "",
                md(t3), "", "(S+UNC+R) − (S+UNC):", "", md(g3), ""]
    except ValueError as e:
        rep += [f"## 3. 생략 — probe 불가 ({e})"]
    except ImportError:
        rep += ["## 3. 생략" + ("" if a.skip_probe else " — scikit-learn 필요 (pip install scikit-learn)")]

    path = os.path.join(a.out, "report.md")
    open(path, "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"[done] {path}")


if __name__ == "__main__":
    main()

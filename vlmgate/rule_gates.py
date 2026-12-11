"""규칙 게이트 대조군 — 학습 게이트와 같은 호출 예산(평균 호출률)으로 맞춘다.

각 함수: (df, budget) → bool ndarray (len(df)). df 는 eval_frames 가 만든 프레임 표 (chunk, frame 순 정렬 가정).
"""
import numpy as np
from .instr import TURN_IDS


def _fill_to_budget(call, budget, rng):
    """규칙이 예산보다 적게 부르면 나머지는 무작위로 채우고, 많이 부르면 무작위로 솎아 예산에 맞춘다."""
    n = len(call); target = int(round(budget * n))
    call = call.copy()
    k = call.sum()
    if k < target:
        idx = np.flatnonzero(~call); pick = rng.choice(idx, target - k, replace=False); call[pick] = True
    elif k > target:
        idx = np.flatnonzero(call); drop = rng.choice(idx, k - target, replace=False); call[drop] = False
    return call


def fixed_interval(df, budget, seed=0):
    """청크 안에서 일정 간격 (샘플 프레임 기준) 호출."""
    call = np.zeros(len(df), bool)
    period = max(1, int(round(1 / max(budget, 1e-6))))
    for _, idx in df.groupby("chunk", sort=False).indices.items():
        order = np.argsort(df["frame"].values[idx]); pos = idx[order]
        call[pos[::period]] = True
    return call


def random_gate(df, budget, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random(len(df)) < budget


def nav_rule(df, budget, seed=0):
    """회전/교차로/진출입 지시문 구간에서 호출 (지시문이 필요한 순간). 예산에 맞춰 채우기/솎기."""
    rng = np.random.default_rng(seed)
    call = df["nav_id"].isin(TURN_IDS).values | (df["is_junction"].fillna(0).values > 0)
    return _fill_to_budget(call, budget, rng)


def ttc_rule(df, budget, seed=0):
    """최근접 보행자/차량 TTC 가 작은 순으로 예산만큼 호출 (위험하면 부르라). TTC 없는 프레임은 거리로 대체."""
    rng = np.random.default_rng(seed)
    ttc = np.fmin(df["ttc_walker"].values.astype(float), df["ttc_vehicle"].values.astype(float))
    dist = np.fmin(df["d_walker"].values.astype(float), df["d_vehicle"].values.astype(float))
    score = np.where(np.isfinite(ttc), ttc, np.where(np.isfinite(dist), 100 + dist, 1e6))  # 작을수록 위험
    n = len(df); target = int(round(budget * n))
    order = np.argsort(score + rng.random(n) * 1e-3)
    call = np.zeros(n, bool); call[order[:target]] = True
    return call


def oracle_delta(df, budget, seed=0):
    """상한선: Δ 가 큰 순으로 예산만큼 호출."""
    n = len(df); target = int(round(budget * n))
    order = np.argsort(-df["delta"].values)
    call = np.zeros(n, bool); call[order[:target]] = True
    return call


RULES = dict(fixed=fixed_interval, random=random_gate, nav=nav_rule, ttc=ttc_rule, oracle=oracle_delta)

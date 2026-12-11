import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from vlmgate.instr import nav_class
df = pd.read_parquet("runs/G_llm_veto/frames_val.parquet").sort_values(["chunk", "frame"]).reset_index(drop=True)
harm = (df.delta_value < 0).astype(int); df["cls"] = df.nav_id.map(nav_class)
# 1) 시간적 불안정성 (1 s = 5 샘플 이동 표준편차, 청크 내)
for col in ["wl_x_llm", "dis_llm", "wf_x_llm"]:
    df[col + "_std"] = df.groupby("chunk")[col].transform(lambda x: x.rolling(5, center=True, min_periods=2).std()).fillna(0)
    print(f"불안정성 {col:10s} AUROC→해로움 {roc_auc_score(harm, df[col+'_std']):.3f}   →이득(Δ>d/2) {roc_auc_score((df.delta_value > df.margin_d/2).astype(int), df[col+'_std']):.3f}")
# 2) 지시문-출력 방향 일관성 (좌/우회전 지시 프레임, LLM 마지막 웨이포인트 횡좌표 부호)
lr = df[df.cls.isin([1, 2]) & (df.wl_x_llm.abs() > 0.3)].copy()
s_left = np.sign(lr[lr.cls == 1].wf_x_llm.median())        # 좌표 부호 관례를 데이터에서 추정 (fast 는 대체로 도로를 따라감)
exp = np.where(lr.cls == 1, s_left, -s_left)
lr["mismatch"] = np.sign(lr.wl_x_llm) != exp
lr["fast_mismatch"] = np.sign(lr.wf_x_llm) != exp
print(f"\n좌/우 지시 프레임 {len(lr):,} (좌표 관례: 좌회전 x{'<' if s_left < 0 else '>'}0)")
for name, m in [("LLM 출력이 지시와 반대", lr.mismatch), ("fast 출력이 지시와 반대", lr.fast_mismatch)]:
    a, b = lr[m], lr[~m]
    print(f"  {name}: {m.mean():.3f} 비율 | 해로움 비율 {(a.delta_value < 0).mean():.3f} vs 일치 {(b.delta_value < 0).mean():.3f} | 평균Δ {a.delta_value.mean():+.4f} vs {b.delta_value.mean():+.4f} | 호출률 {a.call.mean():.3f} vs {b.call.mean():.3f}")
# 3) 오도 조건에서 같은 규칙: LLM 이 (틀린) 지시를 따르면 GT 기준 반대 방향 → 여기선 '주어진 지시' 와의 일치가 아니라 fast 와의 방향 불일치를 봄
m = pd.read_parquet("runs/G_llm_veto/frames_val_misleading.parquet"); m["cls"] = m.nav_id.map(nav_class)
for name, d in [("정상", df), ("오도", m)]:
    t = d[d.cls.isin([1, 2]) & (d.wl_x_llm.abs() > 0.3) & (d.wf_x_llm.abs() > 0.3)]
    opp = np.sign(t.wl_x_llm) != np.sign(t.wf_x_llm)
    print(f"  [{name}] 좌/우 지시 중 LLM·fast 방향 반대 비율 {opp.mean():.3f} | 반대일 때 해로움 {(t[opp].delta_value < 0).mean():.3f} 평균Δ {t[opp].delta_value.mean():+.4f} | 같을 때 {(t[~opp].delta_value < 0).mean():.3f} {t[~opp].delta_value.mean():+.4f}")

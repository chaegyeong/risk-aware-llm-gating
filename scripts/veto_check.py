"""사후 veto 판정: 호출 시 GT 없이 얻는 불일치 신호(fast vs llm 플래너 출력)가 해로움(Δ_v<0)을 예측하는가.
python scripts/veto_check.py runs/G_llm_veto/frames_val.parquet [runs/G_llm_veto/frames_val_misleading.parquet]"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from vlmgate.instr import TURN_IDS

df = pd.read_parquet(sys.argv[1]); df["turn"] = df.nav_id.isin(TURN_IDS)
harm = (df.delta_value < 0).astype(int)
print(f"프레임 {len(df):,}  해로움 비율 {harm.mean():.3f}  호출률 {df.call.mean():.3f}")
print("\n[AUROC: 신호 → Δ_v<0]  (0.5 = 무정보, 회전/비회전 따로)")
for sig in ["dis_llm", "dis_x_llm", "dis_far_llm", "dis_fast", "dis_x_fast"]:
    x = df[sig].values
    a_all = roc_auc_score(harm, x); a_t = roc_auc_score(harm[df.turn], x[df.turn]); a_n = roc_auc_score(harm[~df.turn], x[~df.turn])
    print(f"  {sig:12s} 전체 {a_all:.3f}  회전 {a_t:.3f}  비회전 {a_n:.3f}")
# 이득 예측력도 (불일치가 단순히 |Δ| 크기와만 상관이면 이득 쪽 AUROC 도 높음)
d = df.delta_value.values
print(f"  참고: dis_llm → Δ_v>d/2  AUROC {roc_auc_score((d > df.margin_d.values/2).astype(int), df.dis_llm.values):.3f}")
print(f"  Spearman(dis_llm, Δ_v) = {pd.Series(df.dis_llm).corr(pd.Series(d), method='spearman'):+.3f}")

# 게이트 호출에 veto 적용 시뮬레이션 (프레임 단위 근사: 남은 호출의 ΣΔ)
print("\n[veto 시뮬레이션: G_llm 호출 중 dis_llm 상위 q% 를 버림]  (net = 남은 호출 ΣΔ ×1000/프레임, harm_call = 남은 호출 중 Δ<0 비율)")
c = df[df.call > 0]
for q in [0, 10, 20, 30, 50]:
    thr = np.quantile(c.dis_llm, 1 - q / 100) if q else np.inf
    keep = c[c.dis_llm < thr]
    print(f"  veto {q:2d}%: 호출률 {len(keep)/len(df):.3f}  harm_call {(keep.delta_value < 0).mean():.3f}  "
          f"net {keep.delta_value.sum()/len(df)*1000:6.2f}  (버린 호출 ΣΔ {c[c.dis_llm >= thr].delta_value.sum()/len(df)*1000:+.2f})")

if len(sys.argv) > 2:   # 오도 지시문 조건: 불일치가 커지는가 (틀린 지시문 감지 가능성)
    m = pd.read_parquet(sys.argv[2])
    print(f"\n[오도 지시문] dis_llm 평균 정상 {df.dis_llm.mean():.4f} → 오도 {m.dis_llm.mean():.4f};  회전 프레임 {df[df.turn].dis_llm.mean():.4f} → {m[m.nav_id.isin(TURN_IDS)].dis_llm.mean():.4f}")
    print(f"  오도 조건 Δ_v<0 비율 {(m.delta_value < 0).mean():.3f}, AUROC(dis_llm→Δ_v<0) {roc_auc_score((m.delta_value < 0).astype(int), m.dis_llm.values):.3f}")
    both = pd.concat([df.assign(mis=0), m.assign(mis=1)])
    print(f"  AUROC(dis_llm → 오도 조건 여부) {roc_auc_score(both.mis, both.dis_llm.values):.3f}")

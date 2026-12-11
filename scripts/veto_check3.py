import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from vlmgate.common import load_config, load_chunks, frames_path
from vlmgate.instr import nav_class
cfg = load_config("configs/default.yaml")
tp = pd.concat([pd.read_parquet(frames_path(cfg, c["route"]))[["frame", "tp_x", "tp_y"]].assign(chunk=c["route"]) for c in load_chunks(cfg)
                if c["split"] in ("val", "heldout", "extra")], ignore_index=True)
for name, f in [("정상", "frames_val"), ("오도", "frames_val_misleading")]:
    d = pd.read_parquet(f"runs/G_llm_veto/{f}.parquet").merge(tp, on=["chunk", "frame"], how="left")
    d["cls"] = d.nav_id.map(nav_class)
    t = d[d.cls.isin([1, 2]) & (d.tp_x.abs() > 1.0)]                          # 좌/우 지시 + 목표점이 확실히 한쪽
    exp = np.where(t.cls == 1, -1, 1)                                          # 좌회전 x<0 (veto_check2 에서 확인한 관례)
    bad = np.sign(t.tp_x) != exp
    print(f"[{name}] 좌/우 지시 {len(t):,} 프레임 중 지시↔목표점 방향 불일치 {bad.mean():.3f} | 불일치 시 해로움 {(t[bad].delta_value < 0).mean():.3f} 평균Δ {t[bad].delta_value.mean():+.4f} 호출 {t[bad].call.mean():.3f} | 일치 시 {(t[~bad].delta_value < 0).mean():.3f} {t[~bad].delta_value.mean():+.4f} {t[~bad].call.mean():.3f}")
    # LLM 출력 ↔ 목표점 (정상 조건에서 해로움 예측?)
    u = t[t.wl_x_llm.abs() > 0.3]; opp = np.sign(u.wl_x_llm) != np.sign(u.tp_x)
    print(f"        LLM출력↔목표점 반대 {opp.mean():.3f} | 반대 시 해로움 {(u[opp].delta_value < 0).mean():.3f} Δ {u[opp].delta_value.mean():+.4f} | 같을 때 {(u[~opp].delta_value < 0).mean():.3f} {u[~opp].delta_value.mean():+.4f}")

import numpy as np, pandas as pd
from vlmgate.common import load_config, load_chunks, frames_path
from vlmgate.instr import nav_class, MISLEAD
cfg = load_config("configs/default.yaml")
tp = pd.concat([pd.read_parquet(frames_path(cfg, c["route"]))[["frame", "tp_x", "tp_y"]].assign(chunk=c["route"]) for c in load_chunks(cfg)
                if c["split"] in ("val", "heldout", "extra")], ignore_index=True)
for name, f, mis in [("정상", "frames_val", False), ("오도", "frames_val_misleading", True)]:
    d = pd.read_parquet(f"runs/G_llm_veto/{f}.parquet").merge(tp, on=["chunk", "frame"], how="left")
    given = d.nav_id.map(lambda n: MISLEAD.get(int(n), int(n))) if mis else d.nav_id       # 모델에 실제로 주어진 지시
    d["cls"] = given.map(nav_class)
    lr = d.cls.isin([1, 2]) & (d.tp_x.abs() > 1.0)
    exp = np.where(d.cls == 1, -1, 1)
    d["rule_instr"] = lr & (np.sign(d.tp_x) != exp)                                          # 규칙 A: 주어진 지시 ↔ 목표점 반대
    d["rule_out"] = lr & (d.wl_x_llm.abs() > 0.3) & (np.sign(d.wl_x_llm) != np.sign(d.tp_x))  # 규칙 B: LLM 출력 ↔ 목표점 반대
    print(f"\n[{name}] 좌/우 지시(주어진) {lr.sum():,} 프레임")
    for r in ["rule_instr", "rule_out"]:
        m = d[r]; a, b = d[m & lr], d[~m & lr]
        print(f"  {r:10s} 발동 {m[lr].mean():.3f} | 발동 시 해로움 {(a.delta_value < 0).mean():.3f} Δ {a.delta_value.mean():+.4f} 호출 {a.call.mean():.3f} | 미발동 {(b.delta_value < 0).mean():.3f} {b.delta_value.mean():+.4f}")
    c = d[d.call > 0]
    for r in ["rule_instr", "rule_out"]:
        keep = c[~c[r]]
        print(f"  veto({r}): 호출률 {c.call.mean()*len(c)/len(d):.3f}→{len(keep)/len(d):.3f}  net {c.delta_value.sum()/len(d)*1000:6.2f}→{keep.delta_value.sum()/len(d)*1000:6.2f}  harm_call {(c.delta_value < 0).mean():.3f}→{(keep.delta_value < 0).mean():.3f}")

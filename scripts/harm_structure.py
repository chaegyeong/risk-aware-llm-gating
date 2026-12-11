import pandas as pd, numpy as np
df = pd.read_parquet("runs/G_llm_ext/frames_val.parquet").sort_values(["chunk", "frame"])
ac, agree, base = [], [], (df.delta_value < 0).mean()
for c, g in df.groupby("chunk"):
    d = g.delta_value.values; h = d < 0
    if len(d) > 20:
        ac.append(np.corrcoef(d[:-1], d[1:])[0, 1]); agree.append((h[:-1] == h[1:]).mean())
print(f"Δ_v 지연1 자기상관 = {np.mean(ac):.3f}   이웃 프레임 해로움 일치율 = {np.mean(agree):.3f}  (무작위면 {base**2 + (1-base)**2:.3f})")
# 2초(4샘플) 이동평균 Δ 로 보면 해로운 구간이 얼마나 남나
df["dv_s"] = df.groupby("chunk").delta_value.transform(lambda x: x.rolling(4, center=True, min_periods=1).mean())
print(f"프레임 단위 Δ<0 비율 {base:.3f} → 2초 평균 Δ<0 비율 {(df.dv_s < 0).mean():.3f};  평균 Δ<0 프레임의 ΣΔ = {df.delta_value[df.dv_s < 0].sum()/len(df)*1000:.2f} (프레임 단위 {df.delta_value[df.delta_value < 0].sum()/len(df)*1000:.2f})")

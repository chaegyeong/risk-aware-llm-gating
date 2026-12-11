import pandas as pd
print(f"{'run':16s} {'call':>6s} {'harm_call':>9s} {'benefit':>8s} {'harm':>8s} {'net':>8s}   (호출 프레임 ΣΔ⁺ / ΣΔ⁻ / 합, ×1000/프레임)")
for run in ["G_llm_ext", "G_llm_h5_ext", "G_llm_h20_ext"]:
    df = pd.read_parquet(f"runs/{run}/frames_val.parquet")
    c = df[df.call > 0]; d = c.delta_value
    print(f"{run:16s} {df.call.mean():6.3f} {(d < 0).mean():9.3f} {d.clip(lower=0).sum()/len(df)*1000:8.2f} "
          f"{d.clip(upper=0).sum()/len(df)*1000:8.2f} {d.sum()/len(df)*1000:8.2f}")

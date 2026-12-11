import pandas as pd, numpy as np, json, os, glob, shutil, math
OUT = "outputs/example"
best = None
for f in sorted(glob.glob("data/frames/*.parquet"))[:3000]:
    c = os.path.basename(f)[:-8]
    if not os.path.isdir(f"data/raw/{c}/actors_data"): continue
    t = pd.read_parquet(f, columns=["frame","speed","x","y","theta","ttc_walker","d_walker","command","weather","town"])
    m = t[(t.ttc_walker >= 1.5) & (t.ttc_walker <= 3.0) & (t.d_walker < 15) & (t.speed > 2)]
    m = m[[os.path.exists(f"data/raw/{c}/rgb_full/{int(x):04d}.jpg") for x in m.frame]]
    if len(m):
        r = m.iloc[(m.ttc_walker - 2.2).abs().argmin()]
        if best is None or abs(r.ttc_walker - 2.2) < abs(best[1].ttc_walker - 2.2):
            best = (c, r, t)
        if abs(r.ttc_walker - 2.2) < 0.1: break
c, r, t = best
fr = int(r.frame); raw = f"data/raw/{c}"
print(f"== chunk {c}  frame {fr:04d}  town {r.town}  weather {r.weather}")
print(f"   frame table: speed {r.speed:.2f} m/s  d_walker {r.d_walker:.2f} m  ttc_walker {r.ttc_walker:.2f} s")
a = json.load(open(f"{raw}/actors_data/{fr:04d}.json"))
meas = json.load(open(f"{raw}/measurements/{fr:04d}.json"))
ex, ey = meas["x"], meas["y"]
# ego velocity from neighbouring frames (10 Hz) - avoids heading convention issues
p0 = json.load(open(f"{raw}/measurements/{fr-1:04d}.json")); p1 = json.load(open(f"{raw}/measurements/{fr+1:04d}.json"))
ev = np.array([(p1["x"]-p0["x"])/0.2, (p1["y"]-p0["y"])/0.2])
print(f"   ego: x {ex:.2f} y {ey:.2f} speed {meas['speed']:.2f}  ego vel(from pos) {ev.round(2).tolist()}")
print("   types in frame:", sorted(set(v['tpe'] for v in a.values())))
rows = []
for k, v in a.items():
    if v["tpe"] != 1: continue
    p = np.array(v["loc"][:2]) - np.array([ex, ey]); d = np.linalg.norm(p)
    rel = np.array(v["vel"][:2]) - ev
    close = -(p @ rel) / max(d, 1e-6)
    rows.append((d, k, v, close, d / close if close > 0 else float("inf")))
rows.sort(key=lambda z: z[0])
print("\n== nearest non-vehicle actors (dist, closing speed, ttc)")
for d, k, v, cl, ttc in rows[:3]:
    print(f"  id {k}  tpe {v['tpe']}  dist {d:.2f} m  closing {cl:.2f} m/s  ttc {ttc:.2f} s")
    print("   ", json.dumps(v))
shutil.copy(f"{raw}/rgb_full/{fr:04d}.jpg", f"{OUT}/frame_{fr:04d}.jpg")
for dt in (-20, 0, 10):
    g = fr + dt
    if os.path.exists(f"{raw}/rgb_full/{g:04d}.jpg"): shutil.copy(f"{raw}/rgb_full/{g:04d}.jpg", f"{OUT}/frame_{g:04d}.jpg")
json.dump({"chunk": c, "frame": fr, "ego": {"x": ex, "y": ey, "speed": meas["speed"]},
           "actor": rows[0][2] if rows else None, "ttc_table": float(r.ttc_walker), "d_table": float(r.d_walker)},
          open(f"{OUT}/example.json", "w"), indent=1)
from PIL import Image; print("\n== image size", Image.open(f"{OUT}/frame_{fr:04d}.jpg").size)
print("saved to", OUT, os.listdir(OUT))

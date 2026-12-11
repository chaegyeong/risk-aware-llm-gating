import pandas as pd, yaml, os, pyarrow.parquet as pq
cols = ['chunk', 'frame', 'p_call', 'ped_present', 'ttc_walker', 'd_walker']
G = pd.read_parquet('runs/G3_eval_offval_last_all.parquet', columns=cols)
B = pd.read_parquet('runs/L2_eval_offval_ep1_all.parquet', columns=['chunk', 'frame', 'p_call'])
d = G.merge(B, on=['chunk', 'frame'], suffixes=('_g', '_b'))
d['risk'] = (d.ped_present > 0) & (d.ttc_walker <= 3)
rows = []
for c, g in d.groupby('chunk'):
    r = g.risk.values
    if r.sum() < 3 or (~r).sum() < 20: continue
    rows.append((c, int(r.sum()), g.p_call_g[r].mean(), g.p_call_b[r].mean(), g.p_call_g[~r].mean(), g.p_call_b[~r].mean(), g.d_walker[r].min()))
df = pd.DataFrame(rows, columns=['chunk', 'nrisk', 'G_in', 'B_in', 'G_out', 'B_out', 'min_dw'])
df['score'] = (df.G_in - df.G_out) - (df.B_in - df.B_out)
pd.set_option('display.width', 200)
print(df.sort_values('score', ascending=False).head(10).round(3).to_string(index=False))
cfg = yaml.safe_load(open('configs/adadrive_v2.yaml')); root = cfg['paths']['data_root']; print('data_root', root)
fp = os.path.join(root, 'frames', df.sort_values('score', ascending=False).chunk.iloc[0] + '.parquet')
print(fp, os.path.exists(fp)); print(pq.read_schema(fp)) if os.path.exists(fp) else None

import pandas as pd, numpy as np
cols = ['chunk', 'frame', 'p_call', 'ped_present', 'ttc_walker', 'ttc_vehicle', 'command']
G = pd.read_parquet('runs/G3_eval_offval_last_all.parquet', columns=cols)
B = pd.read_parquet('runs/L2_eval_offval_ep1_all.parquet', columns=['chunk', 'frame', 'p_call'])
d = G.merge(B, on=['chunk', 'frame'], suffixes=('_g', '_b')).sort_values(['chunk', 'frame'])
d['nav'] = d.command.isin([1, 2, 5, 6])
d['cb'] = d.p_call_b > .5
d['cg'] = np.where(d.nav, d.p_call_b > .5, d.p_call_g > .458726)
d['ped'] = (d.ped_present > 0) & (d.ttc_walker <= 3); d['veh'] = d.ttc_vehicle <= 3
rows = []
for c, g in d.groupby('chunk'):
    g = g.reset_index(drop=True)
    for name in ('ped', 'veh'):
        pass
    r = (g.ped | g.veh).values; on = [i for i in range(len(r)) if r[i] and (i == 0 or not r[i - 1])]
    if len(on) < 3: continue
    hit = lambda col: sum(g[col].iloc[max(0, i - 5):i + 8].any() for i in on)
    nped = sum(g.ped.iloc[i:i + 8].any() for i in on)
    rows.append((c, len(on), nped, hit('cg'), hit('cb'), g.cg.mean(), g.cb.mean()))
df = pd.DataFrame(rows, columns=['chunk', 'events', 'ped_ev', 'ours_hit', 'base_hit', 'ours_call', 'base_call'])
df['gap'] = df.ours_hit - df.base_hit
pd.set_option('display.width', 220)
print(df[(df.ours_call <= df.base_call + .05)].sort_values(['gap', 'ped_ev'], ascending=False).head(12).round(2).to_string(index=False))

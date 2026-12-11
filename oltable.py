import pandas as pd, numpy as np
G = pd.read_parquet('runs/G3_eval_offval_last_all.parquet', columns=['chunk','frame','p_call','ttc_walker','ttc_vehicle','is_junction','command'])
B = pd.read_parquet('runs/L2_eval_offval_ep1_all.parquet', columns=['chunk','frame','p_call'])
d = G.merge(B, on=['chunk','frame'], suffixes=('_g','_b')).sort_values(['chunk','frame']).reset_index(drop=True)
nav = d.command.isin([1,2,5,6]).values
pb, pg = d.p_call_b.values > 0.5, d.p_call_g.values > 0.458726
M = {'재현 learned': pb, '이중 게이트': np.where(nav, pb, pg), '단일 게이트 (Ours)': pb | pg}
ped = (d.ttc_walker <= 3).values
veh = ((d.ttc_vehicle <= 3) & (d.is_junction == 0)).values
def events(mask):
    ev = []
    for c, g in d.groupby('chunk').indices.items():
        idx = np.sort(g); m = mask[idx]; i = 0
        while i < len(idx):
            if m[i]:
                j = i
                while j + 1 < len(idx) and (m[j + 1] or (j + 5 < len(idx) and m[j + 1:j + 6].any())): j += 1
                ev.append((idx[max(0, i - 10)], idx[i], idx[j])); i = j + 1
            else: i += 1
    return ev
EP, EV = events(ped), events(veh)
print("프레임 %d, 녹화 구간 %d, 보행자 사건 %d, 차량 사건 %d" % (len(d), d.chunk.nunique(), len(EP), len(EV)))
print("%-16s | 전체 호출 | 회전 구간 호출 | 그 외 호출 | 보행자 사건 호출 | 차량 사건 호출" % "")
for k, c in M.items():
    cov = lambda E: 100 * np.mean([c[a:b + 1].any() for a, _, b in E])
    print("%-16s | %6.1f%% | %10.1f%% | %8.1f%% | %12.1f%% | %10.1f%%" % (k, 100*c.mean(), 100*c[nav].mean(), 100*c[~nav].mean(), cov(EP), cov(EV)))

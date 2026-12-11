import os, pandas as pd, numpy as np
c = os.environ.get("CHUNK", "routes_town03_short_w12_08_22_16_20_10")
G = pd.read_parquet('runs/G3_eval_offval_last_all.parquet', columns=['chunk','frame','p_call','ttc_walker','ttc_vehicle','d_walker','is_junction','command'])
B = pd.read_parquet('runs/L2_eval_offval_ep1_all.parquet', columns=['chunk','frame','p_call'])
d = G[G.chunk == c].merge(B[B.chunk == c], on=['chunk','frame'], suffixes=('_g','_b')).sort_values('frame').reset_index(drop=True)
CMD = {1: "좌회전", 2: "우회전", 3: "직진(교차로)", 4: "차선 유지", 5: "차선변경 좌", 6: "차선변경 우"}
h1 = d.p_call_b > 0.5; h2 = d.p_call_g > 0.458726; call = h1 | h2
print("구간 %s | 프레임 %d | 호출률 %.1f%% (헤드1 %.1f%% / 헤드2만 %.1f%%)" % (c, len(d), 100*call.mean(), 100*h1.mean(), 100*(h2 & ~h1).mean()))
print(" #  프레임 구간     길이 | 누가 부름        | 명령            | 교차로 | 보행자 TTC | 차량 TTC")
i, k = 0, 0
while i < len(d):
    if call[i]:
        j = i
        while j + 1 < len(d) and call[j + 1]: j += 1
        s = d.iloc[i:j + 1]; a, b = h1[i:j + 1].mean(), (h2[i:j + 1] & ~h1[i:j + 1]).mean()
        who = "헤드1" if b == 0 else ("헤드2만" if a == 0 else "둘 다 (헤드1 %.0f%%)" % (100 * a))
        cmds = "/".join(CMD.get(int(x), str(x)) for x in s.command.value_counts().index[:2])
        tw, tv = s.ttc_walker.min(), s.ttc_vehicle.min()
        k += 1
        print("%2d  %5d-%-5d %4d | %-16s | %-15s | %4s | %8s | %8s" % (k, s.frame.iloc[0], s.frame.iloc[-1], len(s), who, cmds,
              "예" if s.is_junction.max() > 0 else "-", ("%.1fs" % tw) if tw < 50 else "-", ("%.1fs" % tv) if tv < 50 else "-"))
        i = j + 1
    else: i += 1

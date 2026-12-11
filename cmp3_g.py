import pandas as pd, numpy as np, glob, os
d0='runs/D1_eval_offval_ep1_risk'
if not os.path.exists(d0+'_all.parquet'):
    pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(d0+'/*.parquet'))]).to_parquet(d0+'_all.parquet')
M={'L2ep1(어댑터X)':'runs/L2_eval_offval_ep1_all.parquet','D1':'runs/D1_eval_offval_ep1_risk_all.parquet','D2i(위험전체 ttc2, ep2)':'runs/D2i_eval_offval_ep2_all.parquet','D3i(혼합+가중, ep0)':'runs/D3i_eval_offval_ep0_all.parquet'}
D={k:pd.read_parquet(v) for k,v in M.items()}
print('프레임', {k:len(v) for k,v in D.items()})
def groups(d):
    big=lambda c: d[c].where(d[c]<1e8, np.inf)
    H={'보행자 8m':big('d_walker')<8,'보행자 TTC≤2':big('ttc_walker')<=2,'차량/이륜 TTC≤2':big('ttc_vehicle')<=2,'should_brake':d.should_brake.astype(bool)}
    H['돌발 전체']=H['보행자 8m']|H['보행자 TTC≤2']|H['차량/이륜 TTC≤2']; H['그 외']=~H['돌발 전체']; H['전체']=pd.Series(True,index=d.index); return H
print('\n[LLM 경로 오차]  (낮을수록 좋음, 괄호 = L2ep1 대비 %)')
print('%-16s'%'구간'+''.join('%22s'%k for k in D))
G={k:groups(v) for k,v in D.items()}; base='L2ep1(어댑터X)'
for g in G[base]:
    b=D[base][G[base][g]].L_out_llm.mean(); row='%-16s'%g
    for k in D:
        v=D[k][G[k][g]].L_out_llm.mean(); row+='%14.4f (%+5.1f%%)'%(v,100*(v-b)/b)
    print(row)
print('\n[앞뒤(감속) 방향: LLM이 fast보다 나은 비율]')
print('%-16s'%'구간'+''.join('%22s'%k for k in D))
for g in G[base]:
    print('%-16s'%g+''.join('%21.1f%%'%(100*(D[k][G[k][g]].L_llm_lon<D[k][G[k][g]].L_fast_lon).mean()) for k in D))

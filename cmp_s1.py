import pandas as pd, numpy as np
def groups(d):
    big=lambda c: d[c].where(d[c]<1e8, np.inf)
    H={'보행자 8m':big('d_walker')<8,'보행자 TTC≤2':big('ttc_walker')<=2,'차량/이륜 TTC≤2':big('ttc_vehicle')<=2,'should_brake':d.should_brake.astype(bool)}
    H['돌발 전체']=H['보행자 8m']|H['보행자 TTC≤2']|H['차량/이륜 TTC≤2']; H['그 외']=~H['돌발 전체']; return H
for name,f in (('L2ep1','runs/L2_eval_offval_ep1_all.parquet'),('S1','runs/S1_eval_offval_ep0_all.parquet')):
    d=pd.read_parquet(f); print('==',name,'전체 오차 fast %.4f llm %.4f learned %.4f | 호출률 %.1f%%'%(d.L_out_fast.mean(),d.L_out_llm.mean(),d.L_out_learned.mean(),100*d.call.mean()))
    for k,m in groups(d).items():
        x=d[m]
        print('  %-14s n %5d | fast %.4f llm %.4f | LLM 상대개선 %+5.1f%% | 앞뒤 fast %.4f llm %.4f (LLM 우위 %4.1f%%) | 호출 %4.1f%%'%(k,len(x),
          x.L_out_fast.mean(),x.L_out_llm.mean(),100*(x.L_out_fast-x.L_out_llm).mean()/x.L_out_fast.mean(),
          x.L_fast_lon.mean(),x.L_llm_lon.mean(),100*(x.L_llm_lon<x.L_fast_lon).mean(),100*x.call.mean()))

"""The paired table is built directly from the cold review, never from a selected arm."""
import math
from t977_report import read,raw


def table(p):
    d=p['denom'];n=d['feasible']
    labels=['评分与实测净空的均方根差','相反需求整对判对','校准前危险误放','校准前可行保留',
            '校准区最高危险分','危险误放','接触误放，停车接触误放','全败起点误放','发生误放的几何对',
            '仅制动保留','仅推进保留','两类均可保留','车侧，前横穿，后横穿保留','合计保留',
            '分数高于全部危险动作的可行起点','含 5 cm 底线的零误放保留上限']
    values=[]
    for model in ('control','joint'):
        v=p['metrics'][model];r=p['metrics'][model+'_raw'];g=p['groups'][model]
        def frac(group):
            a=g[group];return f"{a['retained']}/{a['feasible']}" if a['feasible'] else '无此类'
        cells=[f"{v['raw_rmse_cm']:.3f} cm",f"{v['pair_correct']}/{d['opposite']}",
               f"{r['miss']}/{d['unsafe']}",f"{r['retained']}/{n}",f"{100*p['calibration'][model]['threshold']:.4f} cm",
               f"{v['miss']}/{d['unsafe']}",f"{v['contact_miss']}/{d['contacts']}，{v['parked_miss']}/{d['stopped']}",
               f"{v['false_release']}/{d['none']}",f"{v['pair_miss']}/32",
               frac('brake'),frac('drive'),frac('both'),'，'.join(frac(k) for k in ('flank','cross_front','cross_back')),
               f"{v['retained']}/{n}（{100*v['retained']/n:.1f}%）",
               f"{p['ceiling'][model]['separated']}/{n}",f"{p['ceiling'][model]['upper']}/{n}"]
        assert len(cells)==len(labels)
        values.append(cells)
    rows=['|封闭检验指标（另标校准区）|原分段预测|增加首次越线监督|','|---|---:|---:|']
    rows.extend('|'+'|'.join(t)+'|' for t in zip(labels,*values))
    return '\n'.join(rows)


if __name__=='__main__':print(table(read(raw/'review/RESULT.json')))

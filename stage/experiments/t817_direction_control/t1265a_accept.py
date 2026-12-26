"""Sealed T1265 scoring continuation. No worker, prediction, or physical replay."""
from t1178_control import *
from t1240_response import compare
from t1263_joint import sign
import math,numpy as np
O=R/'t1265_carry_near'
F=R/'t1264_motion_return'
P0=D/'T1265A_SEALED_SCORE.md'
S0='b87e429e144d0bc687436aed282c68f9bfc6b5373c7643d098f941b7e019ac03'
def freeze():
    assert sha(P0)=='31a7a8a2ddce98655672033408da72baaa6a33e44cd85817e7bdbe8706008b4d'
    assert sha(O/'REGISTRATION.json')=='702876820dfe4dc7829610d7f310583e4c43cd6ef07426156151e754aece7b70'
    assert sha(O/'INDEPENDENT_EXCEPTION.json')=='11d89a458ee9b310f88650b9e9cfe4b608bcdf9d69d55259d4e9ff8caf990d36'
    assert sha(O/'FAILURE_1798245116577190628.json')=='39c6242636dd423e1f3b9e17467ec3263882b6407c0f759e5649d8b60c038912'
    assert sha(O/'SEAL.json')=='4b129fe11e51d27cfb2ac80bcbe932dcc47a29a1c539deccbc9d788c545a15e0'
    assert len(list(O.iterdir()))==54 and bytes_used(O)==61515946
    r=load(O/'REGISTRATION.json');pins=r['pins'].copy();ids=set(map(tuple,r['retired']))
    assert len(pins)==4270 and load(O/'SEAL.json')['wall_ns']<load(O/'INDEPENDENT_START.json')['wall_ns']
    assert not any((O/n).exists() for n in ['MAIN_START.json','INDEPENDENT.json','RESULT.json','CLOSEOUT.json','STOP'])
    for p in O.iterdir():
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            v=load(p)
            if 'pid' in v:ids.add((v['pid'],v['ticks']))
    assert len(ids)==1959
    pins[rel(E/'t1265a_score.py')]=sha(E/'t1265a_score.py')
    return pins,ids,r['source']
def quality(rows,cold):
    keys=sorted(k for k,v in rows.items() if v.get('complete') and v['valid'])
    if cold:
        right={k:[sign(y)*sign(rows[k]['truth'])>0 for y in rows[k]['G']] for k in keys}
        errors=[math.fsum(abs(rows[k]['truth']-rows[k]['G'][j]) for k in keys)/len(keys) for j in range(6)]
    else:
        import torch as t
        y=t.tensor([rows[k]['G'] for k in keys],device='cuda',dtype=t.float64)
        z=t.tensor([rows[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((z>1e-10)&(y>1e-10))|((z< -1e-10)&(y< -1e-10))
        right=dict(zip(keys,ok.tolist()));errors=(z-y).abs().mean(0).tolist()
    for k,t in right.items():
        assert rows[k]['old']==t[:5]
        rows[k]['right']=t
    good=[{k for k in keys if right[k][i]} for i in range(6)]
    delta={j:dict(fixed=sorted(good[5]-g),lost=sorted(g-good[5])) for j,g in zip('PDEMF',good)}
    test=all(not v['lost'] for v in delta.values()) and errors[5]<=min(errors[:5])
    m=dict(total=len(rows),n=len(keys),correct=list(map(len,good)),delta=delta,mae=errors,
      wrong=sorted(set(keys)-good[5]),missing=sorted(k for k,v in rows.items() if not v['valid']),
      short=sorted(k for k,v in rows.items() if v['valid'] and not v['complete']),protected=test)
    return m
def score(role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    if not cold:import torch as t
    verify(load(O/'SEAL.json')['files'])
    h=load(O/(tag+'.json'));f=load(F/'FORECAST.json')
    assert not h['labels_read'] and not f['labels_read']
    u,v=[np.load(p/(tag+'_FLOW.npy'),mmap_mode='r',allow_pickle=False) for p in (O,F)]
    assert u.shape==(738400,5) and v.shape==(738400,6)
    prev=load(F/(role+'.json'));old=prev['data']['groups']
    parts={};nearerr=[];maxerr=0.
    for n,z in h['arms'].items():
        if not z['valid']:continue
        st=z['start'];end=st+100*(18-z['k']);a=u[st:end];b=v[st:end]
        err=float(np.max(abs(a[:,:3].sum(1)-b[:,5]+b[:,3])));maxerr=max(maxerr,err);assert err<=1e-9
        y=np.column_stack([a[:,:4],b[:,3],b[:,5]])
        if cold:
            sums=np.array([[math.fsum(vec) for vec in y[j:j+100].T] for j in range(0,len(a),100)])
        else:
            sums=t.tensor(y,dtype=t.float64,device='cuda').reshape(-1,100,6).sum(1).cpu().numpy()
        orig=f['arms'][n]['ten']
        assert all(z['ten'][i]==orig[i] for i in range(10) if i!=6)
        assert abs(sums[:,3].sum()-z['ten'][6])<=1e-9 and abs(sums[:,5].sum()-orig[6])<=1e-9
        assert abs(sum(z['ten'])-z['G'])<=1e-9
        parts[n]=np.column_stack((sums,a[99::100,4]))
        nearerr.append(abs(prev['data']['arms'][n]['errors'][1]+z['ten'][6]-orig[6]))
    assert len(parts)==610
    groups={};tables={}
    for key,field in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        g=groups[key]={}
        for k,z in h['groups'][field].items():
            o=old[key][k];r=g[k]=z.copy()
            assert o['names']==r['names'] and o['valid']==r['valid']
            if not r['valid']:continue
            ns=z['names'];a=[h['arms'][n]['G'] for n in ns]
            if cold:val=math.fsum(x*c for x,c in zip(a,[-1,1] if len(a)==2 else [1,-1,-1,1]))
            else:val=float(np.diff(np.diff(np.asarray(a).reshape(2,2),axis=1).ravel())[0]) if len(a)==4 else a[1]-a[0]
            assert abs(val-z['H'])<=1e-9
            r.update(complete=o['complete'],truth=o['truth'],G=o['G']+[val],old=o.get('right'))
            if key=='squares':continue
            j=parts[ns[1]]-parts[ns[0]];tot=j[:,:6].sum(0)
            assert np.max(abs(tot[:3]-z['parts']))<=1e-9
            assert abs(sum(z['parts'])-(tot[5]-tot[4]))<=1e-9
            assert abs((val-o['G'][4])-(tot[3]-tot[5]))<=1e-9
            w=abs(j[:,0]+j[:,1]);peak=int(np.flatnonzero(w>=max(w)-1e-10)[0]+1) if max(w)>1e-10 else 0
            r.update(beats=j.tolist(),peak=peak,original_RD=o['segments']['all']['near'][0],
                     **{t0:o[t0] for t0 in ('kind','s','pred_s','support','real_conflict','mm')})
        tables[key]=quality(g,cold)
    p,b,x=tables.values()
    assert [w['correct'][:5] for w in (p,b,x)]==[[159,159,159,160,159],[397,397,400,399,402],[52,52,52,52,51]]
    focus={k:groups['pairs'][k] for k in ('53','110','6','12','37','86','94','0','18','22','102','10','118','120','133','34')}
    reg2={k:groups['registered'][k] for k in prev['summary']['tables']['registered']['delta']['E']['fixed']}
    assert len(reg2)==2
    risk=prev['summary']['risk'].copy()
    pool=[v for v in groups['registered'].values() if v['valid'] and v['s']]
    risk['H_conflicts']=sum(v['pred_s']*sign(v['H'])<0 for v in pool)
    assert len(pool)==58 and sum(v['real_conflict'] for v in pool)==46
    assert sum(bool(v['support']) for v in pool)==2
    cases={k:groups['registered'][k] for k in prev['data']['cases']}
    assert len(cases)==13 and all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    def carry(v):
        a,b,c=v['parts'];return a>abs(b)+abs(c)+1e-10
    mae=math.fsum(nearerr)/len(nearerr)
    tests=dict(primary=p['correct'][5]>=162 and p['protected'],registered=b['correct'][5]>=402 and b['protected'],
       interaction=x['n']==64 and x['correct'][5]*100>=95*64 and all(not h['lost'] for h in x['delta'].values()),
       focus=all(focus[k]['right'][5] for k in ['6','12','37','86','94','53','110']),
       target=all(focus[k]['right'][5] for k in ('53','110')) and all(v['right'][5] for v in reg2.values()),
       timeout=sum(focus[k]['right'][5] for k in ['0','18','22','102'])>=2,near=mae<=prev['summary']['F_progress_near_MAE'][1])
    return dict(groups=groups,cases=cases,columns=['FE_carry','FE_beat','FE_other','H_near','E_near','F_near','ID_x_mm']),dict(
      tables=tables,focus=focus,reg2=reg2,risk=risk,H_near_MAE=mae,tests=tests,max_error=maxerr,
      prior_FE={k:carry(focus[k]) for k in ['53','110']},real_timing='NOT_RECOVERED',actor_authorized=False)
def work(role):
    out=start(role)
    if role=='RESULT':
        a,b=[load(out/(r+'.json')) for r in ('INDEPENDENT','MAIN')]
        finish(out,role,'PARTIAL_SEALED_SCORE_REAL_SPLIT_UNAVAILABLE',stats=compare(a['data'],b['data']),
            summary_compare=compare(a['summary'],b['summary']),summary=b['summary'])
    else:
        if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
        d,s=score(role)
        finish(out,role,'SEALED_FORECAST_SCORE',data=d,summary=s,seal=sha(O/'SEAL.json'))
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1265A','t1265a_sealed_score',P0,S0,freeze,[[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','RESULT')],
                dict(MiB=72,physics=0,projection=0,new_forecast=0,training=0,raw_logs=0))

"""Decompose the original cross-fitted errors. Read only predictions, never refit."""
import fcntl
import numpy as np
from t986_trial import R,s,src,t,read,write,OUT,AUTH,fixed

HERE=R/'t986_method'
def analyze():
    assert not s.cal.resource()['overlap']
    for path in (OUT,src.OUT,src.REPORT,R/'t986_report'):
        t.check_receipt(path/'LOCAL_READBACK.json')
    x=read(OUT/'estimate/RESULT.json')
    a=read(OUT/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['metrics']==x['metrics'] and not a['passed']
    y=read(src.OUT/'score/RESULT.json')
    b=read(src.OUT/'audit/RESULT.json')
    assert b['state']=='AUDIT_PASS' and b['analysis']==y['analysis']
    cards=read(src.AUTH)['cards']
    events=[]
    for i,(key,when,side) in enumerate(x['order']):
        q=y['analysis']['table'][int(key[1:])]
        v=q[when]
        u,w=y['rows'][v['first']:v['first']+2]
        assert u['key']==w['key']==key==q['key'] and side==q['side']==cards[key]['layout']
        assert v['cost']==[u['cost'],w['cost']] and v['clear']==[u['clear'],w['clear']]
        d=u['cost']-w['cost']
        delta=np.subtract(u['action'],w['action'])
        mirror=1 if cards[key]['org'][0][1]>cards[key]['pose'][1] else -1
        contact_side=[int(np.argmin(z['gap'])) for z in [u,w] if z['cost']>0]
        assert v['prefix_min']>=.05 and not any(z['outcome'] not in ('arrival','collision') for z in (u,w))
        if u['clear']!=w['clear']:assert (d<0)==u['clear'] and d!=0
        events.append(dict(key=key,time=when,side=side,observed=d,drive_delta=float(delta[0]),steer_aligned_delta=float(mirror*delta[1]),
            switch=u['clear']!=w['clear'],limiting=contact_side,fold=int(key[1:])//16))
    valid=np.array([abs(e['observed'])>=.01 for e in events])
    swap=np.array([e['switch'] for e in events])
    assert len(events)==192 and not np.any(swap & ~valid)
    layer=np.array([e['side'] for e in events])
    time=np.array([e['time'] for e in events])
    observed=np.array([e['observed'] for e in events])
    drive=np.array([e['drive_delta'] for e in events])
    steer=np.array([e['steer_aligned_delta'] for e in events])
    pred={n:np.asarray(z) for n,z in zip(x['arms'],x['prediction'],strict=True)}
    delta=pred['history']**2-2*pred['history']*observed
    assert np.isclose(delta.mean(),a['metrics']['history']['rmse']**2-a['metrics']['zero']['rmse']**2)
    groups={}
    for side in ('all','front','rear'):
        for k in ('both','early','late'):
            mask=np.ones(len(events),bool)
            if side!='all':mask&=layer==side
            if k!='both':mask&=time==k
            lim=[v for j in np.flatnonzero(mask) for v in events[j]['limiting']]
            diff=mask&valid
            def n(hit):return int((hit&mask).sum())
            def count(values,cond):return n((values*observed>0)&(abs(values)>1.e-12)&cond)
            scores={}
            for name,z in pred.items():
                scores[name]=dict(switch_right=count(z,swap),active_right=count(z,valid),
                    predicts_greater_drive_safer=n(valid&(z*drive<0)),sse=float(((z-observed)[mask]**2).sum()))
                if side==k or (side=='all' and k=='both'):assert scores[name]['active_right']==x['metrics'][name]['direction']['correct']
            q=dict(n=int(mask.sum()),active=n(valid),switches=n(swap),limited_by_front=lim.count(0),limited_by_rear=lim.count(1),
                   larger_drive_lower=n(valid&(drive*observed<0)),larger_steer_aligned_lower=n(valid&(steer*observed<0)),
                   drive_equal=n(valid&(drive==0)),steer_equal=n(valid&(steer==0)),
                   sse_delta=float(delta[mask].sum()),sse_delta_active=float(delta[diff].sum()),
                   sse_delta_small=float(delta[mask&~valid].sum()),sse_delta_switch=float(delta[mask&swap].sum()),scores=scores)
            assert np.isclose(q['sse_delta'],scores['history']['sse']-scores['zero']['sse'])
            assert q['limited_by_front']+q['limited_by_rear']==len(lim)
            groups[side+'_'+k]=q
            print(side,k,'eligible,swaps',q['active'],q['switches'],'larger_drive_lower,steer',q['larger_drive_lower'],q['larger_steer_aligned_lower'],
                 'limiting',lim.count(0),lim.count(1),'SSE,active,small,swap',*(round(q['sse_delta'+l],6) for l in ('','_active','_small','_switch')),
                 'swaps correct & predicts larger drive safer',[ (scores[name]['switch_right'],scores[name]['predicts_greater_drive_safer']) for name in x['arms']])
    return dict(analysis='descriptive_only_no_selection',source_sha256=[fixed.sha(p/'RESULT.json') for p in [OUT/'estimate',src.OUT/'score']],
                physical_steps=0,optimizer_steps=0,groups=groups,events=events)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (HERE/'LOCAL_READBACK.json').exists() and not (HERE/'ERRORS.json').exists()
        write(HERE/'ERRORS.json',analyze())

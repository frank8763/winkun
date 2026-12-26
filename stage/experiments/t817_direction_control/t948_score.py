"""Independent-event accounting. Geometry, identities and endpoints only label predictions."""
import numpy as np
import t948_predict as pred
ARMS=['T934','T945','brake']
MODES=['memory','five']
HORIZONS=[200,400]
def training(episodes,guard):
    heads={}
    for m,mode in enumerate(MODES):
        for h in HORIZONS:
            X=[];Y=[]
            for r,z,a,x in episodes:
                _,valid,target=pred.labels(r,h)
                X.append(pred.design(x[:,m],h)[valid]);Y.append(target[valid])
            heads[mode+str(h)]=pred.fit(np.concatenate(X),np.concatenate(Y),guard)
    decels=[]
    for row,z,a,x in episodes:
        if row['arm']=='brake':
            speed=z['states'][:,56].astype(float)
            # Largest observed one-decision speed decrease of each braking trace.
            val=float(np.max(-np.diff(speed))/.2)
            if val>0:decels.append(val)
    return dict(heads=heads,deceleration=float(np.median(decels)) if decels else None,
                brake_samples=len(decels),features=pred.NAMES,physics=sum(r['steps'] for r,_,_,_ in episodes),
                totals={arm:counts([r for r,_,_,_ in episodes if r['arm']==arm]) for arm in ARMS})

def counts(rows):
    assert len(rows)==16
    return dict(n=len(rows),**{k:sum(r['outcome']==k for r in rows) for k in ('arrival','collision','boundary','timeout')},
                stopped=sum(r['stopped_hit'] for r in rows),physics=sum(r['steps'] for r in rows),missing=0)

def labels(row,z,a,card):
    body=a[:,:2]
    low=np.flatnonzero(np.linalg.norm(body[500:]-body[:-500],axis=1)<.025)+500
    hit=bool(row['contacts'])
    assert bool(hit and len(low) and low[-1]==len(a)-1)==row['stopped_hit']
    band=None;at=None
    if len(low):
        k=int(low[0]);at=(k+1)/500.
        delta=a[k:,7:13].reshape(-1,3,2)-body[k]
        c,s=np.cos(a[k,2]),np.sin(a[k,2])
        p=delta@np.array([[c,-s],[s,c]])
        gap=pred.footprint(p[:,:,0],p[:,:,1],np.asarray(card['radii']))
        band=bool(gap.min()<=0)
    visible={}
    for j in range(3):
        k=np.flatnonzero((z['ids']==j).any(1))*100
        visible[str(j)]=dict(first=int(k[0]) if len(k) else None,last=int(k[-1]) if len(k) else None,
            seen_before_cut=bool(len(k) and k[0]<=len(a)-200),seen_in_window=bool(((k>=len(a)-400)&(k<=len(a)-200)).any()))
    who=[str(int(v.rsplit('_',1)[1])) for v in row['contacts']]
    return dict(first_stop_s=at,in_swept_band=band,visibility=visible,contacts=who,
                hit_visible_early=any(visible[j]['seen_before_cut'] for j in who),
                hit_in_window=any(visible[j]['seen_in_window'] for j in who))

def classify(row,p,cold):
    lead=row['steps']-100*np.arange(len(p))
    collision=row['outcome']=='collision'
    alert=p>=.5
    ontime=np.flatnonzero(alert&(lead>=200)&(lead<=400)) if collision else np.array([],int)
    late=bool(collision and (alert&(lead<200)).any() and not len(ontime))
    first=int(lead[ontime[0]]) if len(ontime) else None
    if cold:
        checks=[row['steps']-100*k for k,v in enumerate(p) if v>=.5 and collision and 100*k+200<=row['steps']<=100*k+400]
        assert first==max(checks,default=None)
        assert late==bool(not checks and collision and any(v>=.5 and 100*k+200>row['steps'] for k,v in enumerate(p)))
    any_alarm=np.flatnonzero(alert)
    return dict(lead_steps=first,timely=first is not None,late_only=late,
                miss=bool(collision and not len(ontime) and not late),
                premature=bool(collision and (alert&(lead>400)).any()),
                false_arrival=bool(not collision and row['outcome']=='arrival' and alert.any()),
                first_alert_step=int(any_alarm[0]*100) if len(any_alarm) else None)

def totals(items,mode):
    result={}
    for arm,allowed in [(v,[v]) for v in ARMS]+[('regular',ARMS[:2]),('all',ARMS)]:
        rr=[r for r in items if r['arm'] in allowed]
        hits=[r for r in rr if r['stopped_hit']]
        leads=[r[mode]['lead_steps'] for r in hits if r[mode]['timely']]
        arrival=sum(r['outcome']=='arrival' for r in rr)
        false=sum(r[mode]['false_arrival'] for r in rr)
        result[arm]=dict(n=len(rr),events=len(hits),timely=len(leads),rate=len(leads)/len(hits) if hits else None,
            late_only=sum(r[mode]['late_only'] for r in hits),miss=sum(r[mode]['miss'] for r in hits),
            premature=sum(r[mode]['premature'] for r in hits),arrival=arrival,false_arrival=false,
            false_rate=false/arrival if arrival else None,visible_before=sum(r['hit_visible_early'] for r in hits),
            visible_in_window=sum(r['hit_in_window'] for r in hits),
            lead_seconds=[v/500 for v in leads],median_s=float(np.median(leads)/500) if leads else None,
            any_contact=sum(r['outcome']=='collision' for r in rr),any_timely=sum(r[mode]['timely'] for r in rr))
    return result

def evaluate(episodes,d,fit,work,cold,guard):
    items=[];packets={k:[] for k in fit['heads']}
    for j,(r,z,a,x) in enumerate(episodes):
        guard()
        meta=labels(r,z,a,d['cards'][r['key']])
        data=dict(X=x,steps=100*np.arange(len(x)))
        v=x[:,0,7]
        decel=fit['deceleration']
        data['delay_travel_m']=.2*v
        data['reference_brake_m']=.2*v+.5*v*v/decel if decel else np.full_like(v,np.nan)
        for m,mode in enumerate(MODES):
            for h in HORIZONS:
                key=mode+str(h)
                prob=pred.sigmoid(pred.design(x[:,m],h)@np.asarray(fit['heads'][key]['weights']))
                lead,use,truth=pred.labels(r,h)
                data[key]=prob
                if cold:
                    for k in range(len(prob)):
                        assert truth[k]==(r['outcome']=='collision' and r['steps']<=100*k+h)
                packets[key].append((prob[use],truth[use]))
                if h==400:meta[mode]=classify(r,prob,cold)
        path=work/f'packet{j:02d}.npz'
        if cold:
            with np.load(path,allow_pickle=False) as src:
                assert set(data)==set(src.files)
                for name,arr in data.items():np.testing.assert_array_equal(src[name],arr)
        else:
            with path.open('xb') as f:np.savez_compressed(f,**data)
        items.append(dict(**{k:r[k] for k in ['arm','key','outcome','stopped_hit','steps','min_gap','raw_min','bounds']},**meta))
    scores={}
    for key,parts in packets.items():
        p,y=map(np.concatenate,zip(*parts))
        alert=p>=.5;tp=int((alert&y).sum())
        scores[key]=dict(n=len(y),positive=int(y.sum()),tp=tp,fp=int((alert&~y).sum()),fn=int((~alert&y).sum()),
                         precision=tp/int(alert.sum()) if alert.any() else None,brier=float(((p-y)**2).mean()))
    sums={mode:totals(items,mode) for mode in MODES}
    main=sums['memory']
    ok=all(main[k]['events']>=5 and main[k]['rate']>=.8 for k in ('regular','brake'))
    ok=bool(ok and main['all']['arrival'] and main['all']['false_rate']<=.2)
    return dict(items=items,packet_scores=scores,summary=sums,eligible=ok,physics=sum(r['steps'] for r in items),
                totals={arm:counts([r for r in items if r['arm']==arm]) for arm in ARMS})

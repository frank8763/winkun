"""Post-seal reconstruction only. No telemetry re-decode, model replay or ray casting."""
from t1266_predict import *
from collections import Counter
import cmath
A=R/'t1244_beat_drift'
B=R/'t1244a_score_continuation'
C=R/'t1245_history_slip'
PRE=R/'t1265a_sealed_score'
def angle(v):
    return math.remainder(v,2000*math.pi)
def reference(tag,role,arms,cold):
    a=load(A/(tag+'.json'))['arms'];b=load(B/(role+'.json'))['arms']
    t=arr(A/(tag+'.npy'))
    c=load(C/(tag+'.json'))['order'];motion=load(C/(role+'.json'))['data']['motion']
    v=arr(C/(tag+'.npy'))
    assert set(arms)==set(c)==set(b)==set(motion)
    ref={};tests=[];estim=[];errors=[];keys=[]
    for i,n in enumerate(c):
        z=b[n];k=min(arms[n]['stop'],z['L'])//100
        assert 0<=k<=13
        ref[n]=[]
        for j in range(1,k+1):
            row=z['beats'][j-1];assert row['end']==100*j and row['begin']==100*(j-1)
            err=row['cumulative']+row['steer_delta']
            q=t[a[n]['index'],100*j]
            if cold:
                r=[float(q[l]-e) for l,e in zip([0,1,2,8,9],err)]
                ref[n].append(r)
            else:
                keys.append(n);estim.append(q[[0,1,2,8,9]]);errors.append(err)
        for j,r in enumerate(motion[n]['beats']['new'][:k],1):
            assert 1<=j<=2
            tests.append((n,j,v[i,0],v[i,100*(j-1)],v[i,100*j],[r[l] for l in (0,1,2,5,6)]))
    if not cold:
        import torch as pt
        def cast(q):return pt.as_tensor(np.asarray(q),device='cuda',dtype=pt.float64)
        values=(cast(estim)-cast(errors)).tolist()
        for n,row in zip(keys,values,strict=True):ref[n].append(row)
    assert tests
    if cold:
        worst=0.
        def axis(u):
            w,x,y,z=u[3:7]
            l=complex(1-2*(y*y+z*z),2*(w*z+x*y));return l/abs(l)
        for n,j,o,u,w,err in tests:
            m=1000*(complex(*w[:2])-complex(*u[:2]))/axis(o)
            p=[m.real,m.imag,1000*cmath.phase(axis(w)/axis(u)),1000*w[7],1000*w[9]]
            last=ref[n][j-2] if j>1 else [0.]*5
            cur=ref[n][j-1]
            de=[float(p[l]-err[l]-cur[l]+(last[l] if l<3 else 0.)) for l in range(5)]
            de[2]=angle(de[2]);worst=max(worst,max(map(abs,de)))
    else:
        _,_,o,u,w,err=zip(*tests)
        def theta(b):
            a,x,y,z=b[:,3:7].unbind(1)
            return pt.atan2(2*(a*z+x*y),1-2*(y*y+z*z))
        rot=theta(cast(o));u=cast(u);w=cast(w)
        x,y=(w[:,:2]-u[:,:2]).unbind(1)
        p=pt.stack([x*rot.cos()+y*rot.sin(),y*rot.cos()-x*rot.sin(),theta(w)-theta(u),w[:,7],w[:,9]],1)*1000
        cur=cast([ref[n][j-1] for n,j,*_ in tests])
        last=cast([ref[n][j-2][:3] if j>1 else [0.]*3 for n,j,*_ in tests])
        cur[:,:3]-=last
        de=p-cast(err)-cur
        th=de[:,2]/1000;de[:,2]=1000*pt.atan2(th.sin(),th.cos())
        worst=float(de.abs().max())
    assert worst<=1e-9,worst
    return ref,len(tests),worst
def describe(r,d,i,cold):
    if cold:
        adj=[[[float(a-b) if j!=2 else angle(a-b) for j,(a,b) in enumerate(zip(v,w))] for v,w in zip(r,m)] for m in (d,i)]
        return adj
    res=np.asarray(r)[None]-np.asarray([d,i])
    rad=res[:,:,2]/1000
    res[:,:,2]=np.arctan2(np.sin(rad),np.cos(rad))*1000
    return res.tolist()
def contrast(ns,errors,L,cold):
    if not L:return []
    if cold:
        c=[-1,1] if len(ns)==2 else [1,-1,-1,1]
        return [[[math.fsum(t*errors[n][m][j][l] for t,n in zip(c,ns)) for l in range(5)] for m in range(2)] for j in range(L)]
    a=np.asarray([np.asarray(errors[n])[:,:L] for n in ns])
    y=np.diff(a,axis=0)[0] if len(ns)==2 else np.diff(np.diff(a.reshape(2,2,2,L,5),axis=1)[:,0],axis=0)[0]
    return y.transpose(1,0,2).tolist()
def classx(d,i):
    gain=abs(d)-abs(i);change=d-i
    return dict(RD=d,ID=change,RI=i,gain=gain,winner='I' if gain>1e-9 else 'D' if gain< -1e-9 else 'tie',
       direction='zero' if min(abs(d),abs(change))<=1e-9 else 'opposite' if d*change<0 else 'overshoot' if d*i<0 else 'aligned')
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    fc=load(out/(tag+'.json'))['data'];arms=fc['arms']
    ref,checked,worst=reference(tag,role,arms,cold)
    residuals={};ncut=0
    for n,r in ref.items():
        l=len(r);v=arms[n]
        ncut+=int(l<len(v['FH']))
        residuals[n]=describe(r,v['D'][1:l+1],v['I'][1:l+1],cold) if l else [[],[]]
    prev=load(PRE/(role+'.json'))
    result={};stats={};focus={}
    targets={'pairs':{'53':'D','110':'D'},'registered':{'F6:T1109-F0003-W1-V0-B2':'I','F6:T1109-F0006-W1-V0-B2':'I'},'squares':{}}
    for group,g in fc['groups'].items():
        pool=result[group]={};tally={};fx=[];lost=[];wrong=[];missing=[];short=[]
        for key,w in g.items():
            old=prev['data']['groups'][group][key]
            ns=w['names'];assert ns==old['names'] and old['valid']==w['valid']
            if not w['valid']:missing.append(key);continue
            L=min(len(ref[n]) for n in ns)
            z=contrast(ns,residuals,L,cold)
            increments=[]
            for j,row in enumerate(z):
                if not j:inc=[a[:3]+[None,None] for a in row]
                elif cold:inc=[[float(u-v) for u,v in zip(aa,bb)] for aa,bb in zip(row,z[j-1])]
                else:inc=np.subtract(row,z[j-1]).tolist()
                increments.append(inc)
            j=w['peak_begin']
            if j is None:ev={'winner':'no_peak'}
            elif j>L:ev={'winner':'censored'}
            else:
                a,b=[p[0] for p in z[j-1]] if j else [0.,0.]
                ev=classx(a,b)
            if j is not None:ev.update(beat=j+1,FH=w['FH'][j])
            if not old['complete']:state='short';short.append(key)
            else:
                f,h=old['right'][4:6]
                state='kept' if f and h else 'fixed' if h else 'lost' if f else 'both_wrong'
                if state=='fixed':fx.append(key)
                if state=='lost':lost.append(key)
                if not h:wrong.append(key)
            tally.setdefault(state,Counter())[ev['winner']]+=1
            pool[key]=dict(beats_available=L,state=state,peak=ev,errors=z,increment=increments)
            if key in targets[group]:
                exp=targets[group][key]
                focus[key]=dict(expected=exp,matched=ev['winner']==exp,common=L,state=state,peak=ev,
                  truth=old['truth'],F=old['G'][4],H=old['G'][5],end=z[j] if j is not None and j<L else None)
        tab=prev['summary']['tables'][group]
        assert sorted(fx)==tab['delta']['F']['fixed'] and sorted(lost)==tab['delta']['F']['lost']
        assert sorted(wrong)==tab['wrong'] and sorted(missing)==tab['missing'] and sorted(short)==tab['short']
        stats[group]=dict(complete=tab['n'],FH=tab['correct'][4:6],wrong=sorted(wrong),fixed=sorted(fx),lost=sorted(lost),
            missing=sorted(missing),short=sorted(short),by_state={k:dict(v) for k,v in tally.items()})
    assert len(focus)==4
    cases=prev['data']['cases']
    assert len(cases)==13 and all(r['s']==r['pred_s'] and not r['support'] for r in cases.values())
    return dict(actual=ref,groups=result,columns=['R-D / R-I','x_mm y_mm yaw_mrad left_mrad right_mrad'],cases=list(sorted(cases))),dict(
      arms=len(arms),endpoints=sum(map(len,ref.values())),truncated=ncut,empty=sum(not x for x in ref.values()),
      crosscheck=checked,crosscheck_max=worst,targets=focus,passed=all(v['matched'] for v in focus.values()),
      matched=sum(v['matched'] for v in focus.values()),stats=stats,original_RD_timing='NOT_RECOVERED',actor_authorized=False)

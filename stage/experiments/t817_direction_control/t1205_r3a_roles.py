"""Recover missing T1205-R3A person/time and endpoint fields only."""
from t1178_control import *
from t1165_compare import match
import gzip, re
import numpy as np

A=R/'t1205_body_yaw_rear_tilt_r3a_score'
P=R/'t1205_body_yaw_rear_tilt_r3'
B=R/'t1184_wheel_constraint'
V=R/'t1185_wheel_score'
W=R/'t1203_order_witnesses'
M=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
T=D/'T1205_R3A_SCORE_COMPLETENESS.md'
ADD=A/'SUP_REGISTRATION.json'
ROLES=['SUP_COLD','SUP_MAIN','SUP_CHECK']
METHODS=['base','lateral','yaw','rear_projection','joint']
CH=[0,1,5,9]
COUNTS=dict(last_rear=5,early_rear=144,front=44,complete_none=379)
def stat():
    return dict(exact=0,numeric=0,max_error=0.)
def arm(path):
    return (ROOT/path).with_name('ticks.jsonl.gz')

def reference(paths,base,delta,gaps,model,fold):
    import t1205_cold as cold
    buf=np.zeros_like(base)
    buf[:,:,3]=1
    rows={}
    samples={}
    for i,(name,path) in enumerate(paths.items()):
        if i%80==0:health()
        with gzip.open(arm(path),'rb') as f:
            for k,line in enumerate(f,1):
                if k<600:continue
                assert k<=900
                z=json.loads(line)
                assert z['step']==k and abs(z['time']-.002*k)<1e-10
                if k<900:buf[i,k-600]=z['qpos'][:13]
        L=k-600
        assert 1<=L<=300
        event={(): 'none',('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear'}[tuple(z['contact'])]
        assert z['status']==('timeout' if event=='none' else 'collision')
        target=[L if event=='front' else 0,L if event=='rear' else 0]
        methods={}
        for j,key in enumerate(METHODS):
            d=gaps[j,i]
            h=[next((u for u,v in enumerate(col,1) if v<=0),0) for col in d.T]
            pre=[v if v<=L else 0 for v in h]
            methods[key]=dict(first=pre,entire=h,last=d[L-1].tolist(),minimum=[float(min(x)) for x in d[:L].T])
        rows[name]=dict(length=L,event=event,target=target,methods=methods,fold=fold[i])
    err=cold.channels(base,model)-cold.channels(buf,model)
    totals={}
    for i,(n,r) in enumerate(rows.items()):
        L=r['length']
        x=err[i,:L][:,CH]
        y=x+delta[i,:L][:,CH]
        r['end_signed']=[x[-1].tolist(),y[-1].tolist()]
        for w in ['prefix','terminal']:
            if w=='terminal' and L!=300:continue
            a,b=(x,y) if w=='prefix' else (x[-1:],y[-1:])
            m=np.stack([np.abs(a).sum(0),(a*a).sum(0),np.abs(b).sum(0),(b*b).sum(0)],1)
            for g in (n,'fold_'+str(fold[i]),'all'):
                v=totals.setdefault((w,g),[0,np.zeros((4,4))])
                v[0]+=len(a)
                v[1]+=m
    for (w,g),(cnt,m) in totals.items():
        vals=m/cnt
        vals[:,1::2]=np.sqrt(vals[:,1::2])
        samples.setdefault(g,{})[w]=dict(points=cnt,values=vals.tolist())
    return rows,samples

def vectorized(paths,base,delta,gaps,model,fold):
    import t1205_hot_fixed as hot
    # One-step lag between vehicle state and terminal person event.
    buf=np.zeros_like(base)
    buf[:,:,3]=1
    events=[]
    L=[]
    for i,p in enumerate(paths.values()):
        if i%80==0:health()
        prev=None
        with gzip.open(arm(p)) as f:
            for step,row in enumerate(f,1):
                if step<600:continue
                assert int(re.search(rb'"step":(\d+)',row)[1])==step
                tm=float(re.search(rb'"time":([-+0-9.eE]+)',row)[1])
                assert abs(tm-step/500)<1e-10
                if prev is not None:
                    text=prev.partition(b'"qpos":[')[2].partition(b']')[0]
                    buf[i,step-601]=np.fromstring(text,sep=',',count=13)
                prev=row
        info=json.loads(prev)
        touched=info['contact']
        assert len(touched)<=1 and info['status']==('collision' if touched else 'timeout')
        events.append(('front','rear')[int(touched[0].rsplit('_',1)[1])] if touched else 'none')
        L.append(step-600)
    L=np.asarray(L)
    ix=np.arange(len(L))
    mask=np.arange(300)<L[:,None]
    flag=gaps<=0.
    def hits(z):
        return np.where(z.any(2),z.argmax(2)+1,0)
    first=hits(flag&mask[None,:,:,None])
    entire=hits(flag)
    last=gaps[:,ix,L-1,:]
    low=np.where(mask[None,:,:,None],gaps,np.inf).min(2)
    true=np.stack([(np.asarray(events)==e)*L for e in ('front','rear')],1)
    rows={}
    for i,n in enumerate(paths):
        methods={m:dict(first=first[j,i].tolist(),entire=entire[j,i].tolist(),
                        last=last[j,i].tolist(),minimum=low[j,i].tolist()) for j,m in enumerate(METHODS)}
        rows[n]=dict(length=int(L[i]),event=events[i],target=true[i].tolist(),methods=methods,fold=fold[i])
    actual=hot.channels(buf,model)[:,:,CH]
    baseline=hot.channels(base,model)[:,:,CH]
    err=np.stack((baseline-actual,baseline+delta[:,:,CH]-actual),axis=3)
    terminal=mask & (np.arange(300)==299)
    samples={}
    for i,n in enumerate(rows):
        rows[n]['end_signed']=err[i,L[i]-1].T.tolist()
    def add(g,w,x):
        if not len(x):return
        means=np.abs(x).mean(0)
        rms=np.sqrt(np.mean(np.square(x),axis=0))
        mat=np.stack([means,rms],2).reshape(4,4)
        samples.setdefault(g,{})[w]=dict(points=len(x),values=mat.tolist())
    for w,valid in [('prefix',mask),('terminal',terminal)]:
        add('all',w,err[valid])
        for i,n in enumerate(rows):add(n,w,err[i,valid[i]])
        for j in range(5):add('fold_'+str(j),w,err[valid&(np.array(fold)==j)[:,None]])
    return rows,samples

def route(tag,reg):
    cold=tag=='COLD'
    src=reg['source']['source']
    paths=dict(sorted(src['files']['grid'].items()))
    assert len(paths)==572
    names=list(paths)
    fold=[src['family_fold'][n.split('-V')[0]] for n in names]
    fixed=load(P/(tag+'_INPUT.json'))['detail']['rows']
    assert names==sorted(fixed)==sorted(load(B/(tag+'6.json'))['findings'])
    assert load(P/(tag+'_GAP.json'))['detail']['methods']==METHODS
    base=np.load(B/(tag+'6.npy'),allow_pickle=False)[:,:300]
    pred=np.load(P/(tag+'_FIT_prediction.npy'),allow_pickle=False)
    gaps=np.load(P/(tag+'_GAP_distances.npy'),allow_pickle=False)
    assert (base.shape,pred.shape,gaps.shape)==((572,300,13),(572,300,10),(5,572,300,2))
    assert all(np.isfinite(v).all() for v in (base,pred,gaps))
    rows,errors=(reference if cold else vectorized)(paths,base,pred,gaps,load(M),fold)
    assert sum(r['length']+600 for r in rows.values())==482808
    old=load(V/('INDEPENDENT.json' if cold else 'MAIN.json'))['findings']['rows']
    view=load(W/(tag+'_VIEW.json'))['findings']
    orig=load(A/(tag+'_SCORE_RESULT.json'))
    assert names==orig['names']==sorted(old)
    oldstat=stat()
    for n,r in rows.items():
        end,e,z=old[n]
        assert (end,e)==(r['length']+600,r['event'])
        base0=r['methods']['base']
        match(base0,{k:z['6'][k] for k in base0},oldstat,n)
        for m,v in r['methods'].items():
            original=orig['methods'][m]['records'][n]
            assert (original['event'],original['length'])==(e,end-600)
            for key,u in [('first','prefix_hit'),('entire','full_hit')]:
                assert min((t for t in v[key] if t),default=0)==original[u]
        digest,action,scores=view[n+':6']
        assert digest==fixed[n][0][0] and action==fixed[n][1] and r['fold']==fixed[n][2],n
        r['t1202_logit']=scores[0]
        r['t1202_alert']=bool(scores[0]>=0)
    prior=stat()
    for c,x in zip(CH,errors['all']['prefix']['values']):
        oldrow=orig['components']['all'][str(c)]
        match(x,[oldrow[k] for k in ('base_mae','base_rmse','joint_mae','joint_rmse')],prior)
    return dict(rows=rows,errors=errors),oldstat,prior

"""T1246. Only synthetic inputs before seal. All actual event labels are read in score()."""
from t1178_control import *
from t1243_geometry import local,orient,forward,geometry,split,yaw
from t1240_response import resource,M
from t1246_cross import paths,A,X
import numpy as np, math
EPS=1e-10
def mixtures(a,b,cold):
    if cold:
        v=[]
        for j in range(32):
            q=(b if j&16 else a).copy()
            q[:,0]=(b if j&1 else a)[:,0]
            q[:,1]=(b if j&2 else a)[:,1]
            q[:,[7,9]]=(b if j&8 else a)[:,[7,9]]
            q[:,3:7]=orient(q,yaw(b if j&4 else a)-yaw(q),True)
            v.append(q)
        return np.stack(v,1)
    bits=(np.arange(32)[:,None]&(1<<np.arange(5)))!=0
    dim=[0,1,4,4,4,4,4,3,4,3,4,4,4]
    q=np.where(bits[None,:,dim],b[:,None,:],a[:,None,:])
    turn=np.where(bits[None,:,2],yaw(b)[:,None],yaw(a)[:,None])
    q[:,:,3:7]=orient(q.reshape(-1,13),(turn-yaw(q)).ravel(),False).reshape(len(a),32,4)
    return q
def attribution(d,cold):
    if cold:
        a,b,c,e=d
        s=((c-a)+(e-b))/2;u=((b-a)+(e-c))/2
        i=(e-c)-(b-a)
    else:
        s,u,i=np.asarray([[-.5,-.5,.5,.5],[-.5,.5,-.5,.5],[1.,-1.,-1.,1.]])@d
    assert max(abs(s+u-(d[3]-d[0])))<=1e-9
    return np.stack([s,u,i],axis=1)
def fixture(cold):
    a=np.zeros((2,13));a[:,3]=1.
    b=a.copy();b[:,0]=[.02,-.01];b[:,1]=[-.03,.07];b[:,7]=[.2,-.2];b[:,9]=[-.1,.18]
    b[:,3:7]=orient(a,np.array([.12,-.3]),cold)
    x=mixtures(a,b,cold)
    assert max(np.max(abs(x[:,0]-a)),np.max(abs(x[:,31]-b)))<1e-12
    v=np.stack([x[:,:,0]*(1+x[:,:,7])+yaw(x),x[:,:,1]-x[:,:,9]],axis=2)
    parts=split(v,cold)
    assert np.max(abs(parts.sum(2)-(v[:,31]-v[:,0])))<1e-10
    y=attribution(np.array([[0.,2.],[1.,1.],[2.,3.],[5.,4.]]),cold)
    assert y.tolist()==[[3.,2.,2.],[2.,0.,2.]]
    return dict(five=parts.tolist(),three=y.tolist())
def profiles(jobs,cold,out):
    # j and tau are determined solely in the post-seal score stage.
    role='FORECAST' if cold else 'MAIN_FORECAST'
    a,b,_=paths(cold)
    gap=np.load(out/(role+'_GAP.npy'),mmap_mode='r',allow_pickle=False)
    model=load(M);ans={}
    if cold:dev=None
    else:
        from t1179_main import Device
        dev=Device()
    stride=12 if cold else 60
    for start in range(0,len(jobs),stride):
        resource(out)
        old=[];new=[];ps=[];meta=[]
        for i,n,j,tau,people in jobs[start:start+stride]:
            steps=sorted(set(t for t in [j,j-1,j-50,j-100,min(j,101),tau] if t>0),reverse=True)
            ix=np.asarray(steps)-1
            for poses,acc in [(a,old),(b,new)]:
                v,_=local(poses[i,:tau],None,cold)
                acc.append(v[ix])
            ps.append(forward(people,tau,cold)[ix])
            meta.extend([(i,n,t,t<=j) for t in steps])
        x,y=np.concatenate(old),np.concatenate(new)
        grid=mixtures(x,y,cold)
        da=yaw(y)-yaw(x)
        motion=np.column_stack((1000*(y[:,:2]-x[:,:2]),1000*np.arctan2(np.sin(da),np.cos(da)),
                         1000*(y[:,[7,9]]-x[:,[7,9]])))
        g=geometry(grid.reshape(-1,13),np.repeat(np.concatenate(ps),32,axis=0),model,dev).reshape(-1,32,2,2)
        effect=split(g[:,:,:,0],cold)
        assert np.max(abs(effect.sum(2)-(g[:,31,:,0]-g[:,0,:,0])))<=1e-9
        for z,(i,n,t,four) in enumerate(meta):
            raw=gap[i,:,t-1,:]
            assert np.max(abs(g[z,[0,31],:,0]-raw[[0,3]]))<=1e-9
            row=dict(t=t,old_new=raw[[0,3]].tolist(),body_parts=g[z,[0,31],:,1].astype(int).tolist(),
                     geometry=effect[z].tolist(),pose_change=motion[z].tolist())
            if four:
                row.update(cells=raw.tolist(),effects=attribution(raw,cold).tolist())
            ans.setdefault(n,[]).append(row)
    return ans
def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN'
    role='FORECAST' if cold else 'MAIN_FORECAST'
    h=load(out/(role+'.json'))
    data=load(X/(name+'.json'))['data'];orig=load(A/(name+'.json'))['data']
    fc=load(X/(role+'.json'))['predictions']
    gap=np.load(out/(role+'_GAP.npy'),mmap_mode='r',allow_pickle=False)
    jobs=[];arms={}
    for n,r in h['records'].items():
        i=r['index'];L=r['limit']
        a=orig['arms'][n];b=data['arms'][n]
        assert a['event']==b['event'] and a['contact']==b['contact'] and a['valid'] and b['valid']
        for pos,v in [(0,a),(3,b)]:
            want=[v['pred_event'],v['pred_contact']] if (v['pred_contact'] or 1801)<=L else ['none',0]
            assert r['clocks'][pos]==want
        if a['contact'] or a['pred_contact'] or b['pred_contact']:
            tau=min(L,a['contact'] or L)
        elif cold:
            tau=1+min(range(L),key=lambda t:min(gap[i,0,t].min(),gap[i,3,t].min()))
        else:
            tau=1+int(np.argmin(np.minimum(gap[i,0,:L],gap[i,3,:L]).min(1)))
        j=min([tau]+r['stops'])
        short=gap[i,[0,3],j-1,:]
        if cold:near=int(min(short[:,1])<min(short[:,0]))
        else:near=int(np.argmin(short.min(0)))
        arms[n]=dict(native=[a['event'],a['contact']],prior=[a['pred_event'],a['pred_contact']],
                 current=[b['pred_event'],b['pred_contact']],old_error=a['failed_contact'],new_error=b['failed_contact'],
                 false_permit=b['failed_clear'] and b['first'] is not None,
                 false_reject=b['failed_clear'] and b['first'] is None,tau=tau,j=j,nearest=near)
        jobs.append((i,n,j,tau,fc[n]['people']))
    if cold:
        blocks=parallel(out,name,cold,jobs,True)
        rows={key:v for block in blocks for key,v in block.items()}
    else:rows=profiles(jobs,False,out)
    assert rows.keys()==arms.keys()
    for n,v in arms.items():v['points']=rows[n]
    pairs={}
    for n,(x,y) in src['pairs'].items():
        a,b=orig['pairs'][n],data['pairs'][n]
        assert [a[k] for k in ['s','valid','kind']]==[b[k] for k in ['s','valid','kind']]
        assert b['valid']==(x in arms and y in arms)
        z=pairs[n]={k:b[k] for k in ('s','valid','kind','supported')}
        if b['valid']:
            assert abs(a['C']-b['baseline'])<=1e-9
            z.update(old=a['C'],new=b['C'],moved=b['moved'])
            if b['s']:
                assert b['correct']==(b['s']*b['C']>EPS) and a['correct']==(a['s']*a['C']>EPS)
                z.update(before=a['correct'],now=b['correct'],tie=b['tie'])
    return dict(arms=arms,pairs=pairs,missing=h['missing'])
def at(r,t):
    return next(x for x in r['points'] if x['t']==t)
def verdict(r,side):
    p=at(r,r['j'])
    s,u,i=p['effects'][side]
    q=[v[side] for v in p['cells']]
    delta=q[3]-q[0]
    switch=((q[2]-q[0]>EPS and q[3]-q[1]<-EPS) or (q[2]-q[0]<-EPS and q[3]-q[1]>EPS))
    tag='state' if abs(s)>abs(u)+EPS else ('commands' if abs(u)>abs(s)+EPS else 'tie')
    z=at(r,r['tau'])['geometry'][side]
    y=at(r,r['tau'])['old_new']
    dx=y[1][side]-y[0][side]
    return dict(signed_gap_change=delta,state=s,commands=u,interaction=i,dominant=tag,opposite=switch,
         state_ok=r['j']==r['tau'] and tag=='state' and s*delta>0.,
         x_ok=abs(z[0])>max(map(abs,z[1:]))+EPS and z[0]*dx>0.,five_at_tau=z,
         largest=['x','y','yaw','steer','other'][int(np.argmax(np.abs(z)))])
def collect(data):
    arms=data['arms'];pairs=data['pairs']
    summary={}
    for key in ('all','gain','loss','collision'):
        z={n:p for n,p in pairs.items() if p['s'] and key in ('all',p['kind'])}
        g={n:r for n,r in z.items() if r['valid']}
        summary[key]=dict(total=len(z),valid=len(g),correct=sum(v['now'] for v in g.values()),
             support=sum(v['supported'] for v in g.values()),ties=sorted(n for n,v in g.items() if v['tie']),
             wrong=sorted(n for n,v in g.items() if not v['tie'] and not v['now']),
             fixed=sorted(n for n,v in g.items() if v['now'] and not v['before']),
             lost=sorted(n for n,v in g.items() if v['before'] and not v['now']))
    before={n for n,r in arms.items() if r['old_error']}
    after={n for n,r in arms.items() if r['new_error']}
    cases={}
    for task,ending,side in [('t1109_fork','F0010-W0-V1-B1',0),('t1109_fork','F0010-W0-V1-B2',0),
                              ('t1110_natural','F0003-W0-V1-B4',1),('t1110_natural','F0004-W1-V0-B0',1)]:
        n,=[n for n in arms if '/'+task+'/' in n and n.endswith(ending) and n.startswith('6|')]
        r=arms[n];v=verdict(r,side)
        assert n in (after-before if side==0 else after&before)
        cases[n]=dict(**v,j=r['j'],tau=r['tau'],side=side,ok=v['state_ok'] and (side==1 or v['x_ok']))
    def group(names):
        z=[verdict(arms[n],arms[n]['nearest']) for n in sorted(names)]
        return dict(n=len(z),earlier=sum(arms[n]['j']<arms[n]['tau'] for n in names),
             dominant={k:sum(v['dominant']==k for v in z) for k in ('state','commands','tie')},
             sign_switch=sum(v['opposite'] for v in z),interaction_over_main=sum(abs(v['interaction'])>
               max(abs(v['state']),abs(v['commands']))+EPS for v in z))
    return dict(cases=cases,hypothesis=all(v['ok'] for v in cases.values()),groups=dict(all=group(arms),
               fixed=group(before-after),lost=group(after-before),persistent=group(before&after)),
              missing=len(data['missing']),false_permit=sum(bool(v['false_permit']) for v in arms.values()),
              false_reject=sum(bool(v['false_reject']) for v in arms.values()),pairs=summary,
              unordered=sum(not r['s'] for r in pairs.values()),unordered_moved=sorted(n for n,p in pairs.items()
              if not p['s'] and p.get('moved')),fixed=sorted(before-after),lost=sorted(after-before),
              persistent=sorted(before&after))
def audit(data,s):
    assert len(data['arms'])==610 and s['missing']==62 and len(data['pairs'])==448
    assert [s['pairs'][key]['correct'] for key in ['all','gain','loss','collision']]==[53,9,4,40]
    assert [len(s[key]) for key in ('fixed','lost','persistent')]==[3,2,5]
    assert sum(s['groups']['all']['dominant'].values())==610 and len(s['cases'])==4
    for n,r in data['arms'].items():
        for p in r['points']:
            assert ('cells' in p)==(p['t']<=r['j'])
            for h in (0,1):
                delta=p['old_new'][1][h]-p['old_new'][0][h]
                assert abs(delta-math.fsum(p['geometry'][h]))<=1e-9
                if 'cells' in p:
                    x,y,z,w=(v[h] for v in p['cells'])
                    a,b,i=p['effects'][h]
                    assert max(abs(a+b-delta),abs(i-w+z+y-x),abs(a-(z-x+i/2)),abs(b-(y-x+i/2)))<=1e-9
    for n,r in s['cases'].items():
        t=at(data['arms'][n],r['j']);h=r['side'];s0,u,_=t['effects'][h]
        delta=t['old_new'][1][h]-t['old_new'][0][h]
        ok=r['tau']==r['j'] and abs(s0)-abs(u)>EPS and delta*s0>0
        if h==0:
            x,*others=t['geometry'][h]
            ok=ok and abs(x)-max(map(abs,others))>EPS and x*delta>0
        assert ok==r['ok']

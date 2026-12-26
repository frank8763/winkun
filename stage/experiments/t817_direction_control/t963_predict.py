"""Action-conditioned three-gap critic, trained on factorial single-step interventions.
No geometry IDs, poses, clocks or post-treatment observations are inputs.
"""
import math
import numpy as np
import t948_predict as sensor
STEPS=240
# Four action codes in canonical order. Second coordinate relative to the front pedestrian's side.
H=np.array([[1.,d,s,d*s] for d in (-1,1) for s in (-1,1)])
def features(hist):
    assert hist.shape==(7,120)
    obs=[];sparse=[]
    for k,x in enumerate(hist.astype(float)):
        yaw=math.atan2(hist[0,49],hist[0,50])-math.atan2(x[49],x[50])
        rot=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
        ego=-10*x[51:53]@rot
        arcs=[((pos-ego)@rot.T,r) for pos,r in sensor.arcs(x,ego,rot)]
        front=[(pt,r) for pt,r in arcs if .16<pt[0]<1.48]
        if front:
            xy,r=min(front,key=lambda v:np.linalg.norm(v[0]))
            obs.append((k,ego+xy@rot,r))
        ranges=6*x[:48]
        near=np.flatnonzero((ranges<1.9)&(sensor.UV[:,0]<-.28))
        sparse.append(min(ranges[near],default=1.9))
    if obs:
        side=math.copysign(1.,obs[-1][1][1]-ego[1])
        i,a,_=obs[0];j,b,rad=obs[-1]
        vel=(b-a)/max(.2,(j-i)*.2)
        dx,dy=b-ego+vel*(6-j)*.2
        dy*=side;vx,vy=vel*[1.,side]
    else:
        side=1.;dx,dy,vx,vy,rad=.8,.8,0.,0.,.23
    speed=float(hist[6,56])
    t=np.arange(9)*.2
    g=sensor.footprint(dx+(vx-speed)*t,dy+vy*t,rad)
    return list(map(float,[side,dx,dy,vx,vy,rad,speed,len(obs)/7,
           min(g),sparse[0],min(sparse),sum(x<1.9 for x in sparse)/7,
           sum(sparse[:3])/3,sum(sparse[-3:])/3]))

def arrays(rows):
    x=[];y=[]
    for key,r in sorted(rows.items()):
        assert list(r['arms'])==['brake_minus','brake_plus','drive_minus','drive_plus']
        x.append(r['x'][1:]);a=[v['gap'] for v in r['arms'].values()]
        y.append(a if r['x'][0]>0 else [a[i] for i in [1,0,3,2]])
    return np.array(x),np.array(y)

def check():
    assert np.array_equal(H.T@H,4*np.eye(4))
    x=np.arange(12).reshape(4,3)/100
    assert np.max(abs(H@(H.T@x/4)-x))<1e-13
    h=np.zeros((7,120),np.float32);h[:,:48]=1.;h[:,50]=1.
    assert features(h)==features(h.copy())
    return dict(synthetic=True,inputs=len(features(h))-1,steps=STEPS,causal_packets=7)

def fit(rows,guard):
    import torch as torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(963)
    X,Y=arrays(rows);assert len(X)==64 and all(k.startswith('F') for k in rows)
    mu=X.mean(0);sd=np.maximum(.015,X.std(0))
    x=torch.tensor(np.clip((X-mu)/sd,-4,4),dtype=torch.float64)
    # Orthogonal transform separates the history level from each action contrast.
    truth=np.einsum('ab,nbc->nac',H.T,Y)/4
    prior=truth.mean(0)
    scale=np.maximum(truth.std(0),.004)
    target=torch.tensor(((truth-prior)/scale).reshape(len(X),12),dtype=torch.float64)
    net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],24),torch.nn.Tanh(),
        torch.nn.Linear(24,16),torch.nn.Tanh(),torch.nn.Linear(16,12)).double()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01,foreach=False)
    history=[]
    for k in range(STEPS):
        if k%10==0:guard()
        optimizer.zero_grad(set_to_none=True)
        loss=((net(x)-target)**2).mean()
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.))
        assert math.isfinite(norm) and (norm>0 or k>0)
        if k in (0,STEPS-1):history.append([k+1,float(loss.detach()),norm])
        optimizer.step()
    return dict(mean=mu.tolist(),sd=sd.tolist(),level=prior.tolist(),scale=scale.tolist(),
          params=[a.detach().numpy().tolist() for a in net.parameters()],gradient=history,steps=STEPS)

def predict(x,model):
    z=np.clip((x-model['mean'])/model['sd'],-4,4)
    m=list(map(np.array,model['params']))
    for i in (0,2,4):
        z=z@m[i].T+m[i+1]
        if i<4:z=np.tanh(z)
    prior=np.array(model['level'])
    beta=prior+z.reshape(-1,4,3)*model['scale']
    avg=np.repeat(beta[:,0:1],4,axis=1)
    add=avg+(H[:,1:]@prior[1:])[None,:,:]
    return dict(blind=avg,additive=add,conditioned=H@beta)

def counts(rows):
    out={}
    for arm in next(iter(rows.values()))['arms']:
        v=[r['arms'][arm] for r in rows.values()]
        out[arm]=dict(n=len(v),physics=sum(e['steps'] for e in v),
             front=sum('real_circle_obs_0' in e['contacts'] for e in v),
             rear=sum('real_circle_obs_1' in e['contacts'] for e in v),
             completed=sum(not e['contacts'] for e in v),stopped=sum(bool(e['stopped']) for e in v),
             clear=sum(e['gap'][-1]>=.05 for e in v))
    return out

def contrast(y):return y[:,2:,2].mean(axis=1)-y[:,:2,2].mean(axis=1)

def score(rows,model):
    x,y=arrays(rows)
    assert len(x)==32 and all(k.startswith('H') for k in rows)
    results={};pred=predict(x,model);errors={}
    truth=contrast(y)
    yes=truth>=.005;no=truth<=-.005
    for key,a in pred.items():
        e=(a-y)*100
        errors[key]=(e[:,:,2]**2).mean(axis=1)
        z=contrast(a)
        sel=np.argmax(a[:,:,2],axis=1)
        results[key]=dict(rmse_cm=float(np.sqrt(errors[key].mean())),mae_cm=np.abs(e).mean(axis=(0,1)).tolist(),
             gap_delta_mae_cm=float(np.mean(abs(z-truth))*100),
             front_drive_delta_cm=float(np.mean(a[:,2:,0]-a[:,:2,0])*100),
             rear_drive_delta_cm=float(np.mean(a[:,2:,1]-a[:,:2,1])*100),
             false_safe=int(((a[:,:,2]>=.05)&(y[:,:,2]<.05)).sum()),
             false_alarm=int(((a[:,:,2]<.05)&(y[:,:,2]>=.05)).sum()),
             drive_correct=int((z[yes]>1e-10).sum()),brake_correct=int((z[no]<-1e-10).sum()),
             signs=int(((yes&(z>1e-10))|(no&(z< -1e-10))).sum()))
    rng=np.random.default_rng(963)
    idx=rng.integers(0,len(x),(10000,len(x)))
    ci={};checks={}
    m=results['conditioned']
    for ref in ('blind','additive'):
        gap=errors[ref]-errors['conditioned']
        ci[ref]=np.quantile(gap[idx].mean(1),[.025,.975]).tolist()
        checks[ref+'_rmse']=m['rmse_cm']<=.95*results[ref]['rmse_cm']
        checks[ref+'_ci']=ci[ref][0]>0.
        checks[ref+'_miss']=m['false_safe']<=results[ref]['false_safe']
    checks.update(both_directions=bool(yes.sum()>=4 and no.sum()>=4),
         drive=m['drive_correct']>=.65*max(1,int(yes.sum())),brake=m['brake_correct']>=.65*max(1,int(no.sum())),
         signs=m['signs']>results['additive']['signs'],sides=all(m['mae_cm'][i]<=results['blind']['mae_cm'][i] for i in [0,1]))
    return dict(summary=dict(n=32,arms=128,metrics=results,delta_mse_ci_cm2=ci,
       favors_drive=int(yes.sum()),favors_brake=int(no.sum()),ties=int((~(yes|no)).sum()),
       unsafe=int((y[:,:,2]<.05).sum()),checks=checks,gate=all(checks.values())),
       keys=sorted(rows),observed=y.tolist(),predicted={k:v.tolist() for k,v in pred.items()})

def independent(rows,model,analysis):
    # Scalar-network replay and totals using raw arm order and explicit canonical side.
    err=[];miss=0;pos=neg=0
    for key,r in sorted(rows.items()):
        a=[min(4,max(-4,(v-m)/s)) for v,m,s in zip(r['x'][1:],model['mean'],model['sd'],strict=True)]
        pars=model['params']
        for k in [0,2,4]:
            a=[b+math.fsum(u*v for u,v in zip(w,a,strict=True)) for w,b in zip(pars[k],pars[k+1],strict=True)]
            if k<4:a=list(map(math.tanh,a))
        i=analysis['keys'].index(key)
        diffs=[]
        for j,row in enumerate(r['arms'].values()):
            d=(-1,1)[j//2];s=(-1,1)[j%2]*r['x'][0];order=(j if r['x'][0]>0 else j^1)
            diffs.append(d*row['gap'][2]/2)
            for col,gap in enumerate(row['gap']):
                b=[model['level'][h][col]+a[3*h+col]*model['scale'][h][col] for h in range(4)]
                val=b[0]+d*b[1]+s*b[2]+s*d*b[3]
                assert abs(val-analysis['predicted']['conditioned'][i][order][col])<1e-12
                assert gap==analysis['observed'][i][order][col]
                if col==2:
                    err.append((100*(val-gap))**2);miss+=int(gap<.05<=val)
        pos+=int(sum(diffs)>=.005);neg+=int(sum(diffs)<=-.005)
    summary=analysis['summary'];m=summary['metrics']['conditioned']
    assert (pos,neg,miss)==(summary['favors_drive'],summary['favors_brake'],m['false_safe'])
    assert abs(math.sqrt(sum(err)/128)-m['rmse_cm'])<1e-10


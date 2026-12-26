"""T1243. Post-seal common-prefix measurements only."""
from t1178_control import *
import gzip,math,itertools
import numpy as np
from t1243_geometry import hit,local,forward,yaw,factorial,split,geometry
G=R/'t1236_handoff_feasibility'
X=R/'t1242_remainder'
def cards(src):
    m=load(G/'REGISTRATION.json')['source']['pairs']
    book=load(R/'t1137_hold/REGISTRATION.json')['cards']
    out={}
    for key,arms in src['pairs'].items():
        k,_,_,tag,_=m[key];c=book[tag]
        assert c['split']=='TRAIN' and c['radius'][:2]==[.22,.22]
        for arm in arms:
            assert k==src['tasks'][arm][0] and out.setdefault(arm,c)==c
    assert out.keys()==src['tasks'].keys()
    return out
def decode(job,cold):
    i,name,k,folder,card,limit=job
    offset=100*k
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as f:
        if cold:
            rows=[json.loads(l) for l in itertools.islice(f,offset-1,None)]
        else:
            rows=list(map(json.loads,list(f)[offset-1:]))
    N=len(rows)-1
    assert 0<N<=1800-offset and all(r['step']==offset+j for j,r in enumerate(rows))
    assert not any(r['contact'] for r in rows[:-1])
    event={(): 'none',('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear'}[tuple(rows[-1]['contact'])]
    assert N+offset==1800 or event!='none'
    L=min(N,limit);r=rows[:L+1]
    if cold:
        q=np.array([u['qpos'][:13] for u in r])
        w=np.stack([np.array(o)+np.arange(offset+1,offset+L+1)[:,None]*.002*np.array(v) for o,v in zip(card['origin'][:2],card['velocity'][:2])],1)
        mm=[min((row['gap'][j]*1000,ix) for ix,row in enumerate(rows[1:],1)) for j in (0,1)]
    else:
        q=np.asarray([u['qpos'] for u in r])[:,:13].copy()
        w=np.asarray(card['origin'][:2])[None]+np.arange(offset+1,offset+L+1)[:,None,None]/500*np.asarray(card['velocity'][:2])[None]
        g=np.asarray([u['gap'][:2] for u in rows[1:]])*1000
        mm=zip(g.min(0).tolist(),(g.argmin(0)+1).tolist())
    real,people=local(q,w,cold)
    surface=np.asarray([u['surface'][:2] for u in r[1:]])*1000
    gaps=np.asarray([u['gap'][:2] for u in r[1:]])*1000
    assert real.shape==(L+1,13) and people.shape==(L,2,2)
    return (i,name,N,event,real,people,surface,gaps,[list(v) for v in mm])
def solve(batch,paths,fc,sealed,model,dev):
    cold=dev is None
    out={};traj=[];pts=[];branches=[];persons=[];work=[]
    for i,n,N,actual,q,w,surface,gaps,mm in batch:
        L=len(w);a=fc[n]
        real0=[actual,N] if actual!='none' and N==L else ['none',0]
        pp=sealed[i,:L];forecast=hit(pp[:,:,0],cold)
        end=L if (real0[1] or forecast[1]) else int(np.argmin(pp[:,:,0].min(1)))+1
        indices=[end-j-1 for j in (0,1,50,100) if end>j]
        p,_=local(paths[i,:L+1],None,cold)
        u=forward(a['people'],L,cold)
        traj.extend([q[:-1],p[:-1],q[:-1]])
        pts.extend([u,w,w])
        ix=np.asarray(indices)
        z,m=factorial(p[ix],q[ix],u[ix],w[ix],q[ix+1],cold)
        branches.append(z);persons.append(m)
        car=(p[ix,:2]-q[ix,:2])*1000
        d=yaw(p[ix])-yaw(q[ix])
        yawdiff=1000*np.arctan2(np.sin(d),np.cos(d))
        dr=(u[ix]-w[ix])*1000
        work.append((n,L,N,actual,real0,forecast,mm,indices,pp[ix],surface[ix],gaps[ix],car,yawdiff,dr))
    common=geometry(np.concatenate(traj),np.concatenate(pts),model,dev)
    extra=geometry(np.concatenate(branches).reshape(-1,13),np.concatenate(persons).reshape(-1,2,2),model,dev).reshape(-1,33,2,2)
    decomp=split(extra[:,:32,:,0],cold)
    assert np.max(abs(decomp.sum(2)-extra[:,31,:,0]+extra[:,0,:,0]))<=1.e-9
    t=z=0
    for n,L,N,actual,real0,forecast,mm,indices,pp,surface,gaps,car,yawdiff,dr in work:
        B=common[t:t+L*3].reshape(3,L,2,2);t+=L*3
        events=[forecast]+[hit(b[:,:,0],cold) for b in B]
        item=out[n]=dict(native=[actual,N],target=real0,events=events,L=L,actual_gap_min=mm,points=[])
        for j,idx in enumerate(indices):
            val=extra[z];v=np.stack([pp[j],*B[:,idx]])
            # PP, RP, PR, RR. Check the same hybrids via two coordinate constructions.
            assert np.max(abs(v[:,:,0]-val[[31,16,15,0],:,0]))<=1e-9
            a,b,c,d=v[:,:,0]
            if cold:
                veh=((a-b)+(c-d))/2;ped=((a-c)+(b-d))/2
            else:
                veh,ped=np.array([[.5,-.5,.5,-.5],[.5,.5,-.5,-.5]])@v[:,:,0]
            assert abs(veh+ped-a+d).max()<=1e-9
            item['points'].append(dict(j=idx+1,dist=v[:,:,0].tolist(),part=v[:,:,1].astype(int).tolist(),
                vehicle=veh.tolist(),pedestrian=ped.tolist(),five=decomp[z].tolist(),xy=car[j].tolist(),
                yaw=float(yawdiff[j]),person_xy=dr[j].tolist(),post=val[32,:,0].tolist(),
                surface=surface[j].tolist(),gap=gaps[j].tolist(),native=real0[0] if real0[1]==idx+1 else 'none'))
            z+=1
    assert z==len(extra) and t==len(common)
    return out
def tags(traces,old):
    for name,v in traces.items():
        y=old['arms'][name];pred=v['events'][0];obs=v['native'][0]
        assert y['valid'] and y['event']==obs
        assert y['contact']==(v['native'][1] if obs!='none' else None)
        fc=y['pred_event']
        assert pred==([fc,y['pred_contact']] if y['pred_contact'] and y['pred_contact']<=v['L'] else ['none',0])
        v['pred_event']=fc
        v['group']=('FP' if obs=='none' else 'FN' if fc=='none' else 'role') if obs!=fc else ('clear' if obs=='none' else 'matched')
        v['ok']=[h[0]==v['target'][0] for h in v['events']]
        v['errors']=[h[1]-v['target'][1] if h[0]==v['target'][0] and h[0]!='none' else None for h in v['events']]
    return traces
def report(rows,shadow,old):
    summary={};exceptions={}
    for tag in ('all','FP','FN','errors','clear','matched'):
        def include(v):return tag=='all' or v['group']==tag or (tag=='errors' and v['group'] in ('FP','FN','role'))
        selected=[v for v in rows.values() if include(v)]
        cold=[v for v in shadow.values() if include(v)]
        assert len(selected)==len(cold)
        a=np.array([v['ok'] for v in selected],dtype=bool)
        h=summary[tag]=dict(n=len(a),correct=a.sum(0).tolist(),fixed=(~a[:,0:1]&a).sum(0).tolist(),lost=(a[:,0:1]&~a).sum(0).tolist(),
               unified=int((a[:,1]&~a[:,2]&a[:,3]).sum()),rr_time_exact=sum(v['errors'][3]==0 for v in selected))
        for j in range(4):
            assert h['correct'][j]==sum(v['target'][0]==v['events'][j][0] for v in cold)
            assert h['fixed'][j]==sum((not v['ok'][0]) and v['ok'][j] for v in cold)
            assert h['lost'][j]==sum(v['ok'][0] and (not v['ok'][j]) for v in cold)
    assert [summary[t]['n'] for t in ('all','FP','FN','clear','matched')]==[610,7,1,363,239]
    for n,v in rows.items():
        if v['group'] not in ('FP','FN'):continue
        event=v['pred_event'] if v['group']=='FP' else v['native'][0]
        idx=('front','rear').index(event)
        pt=v['points'][0];f=pt['five'][idx]
        assert v['target'][0]==('none' if v['group']=='FP' else event)
        exceptions[n]=dict(group=v['group'],event=event,events=v['events'],j=pt['j'],
            actual_min=v['actual_gap_min'][idx],surface=pt['surface'][idx],post=pt['post'][idx],
            d=[x[idx] for x in pt['dist']],part=[x[idx] for x in pt['part']],veh=pt['vehicle'][idx],ped=pt['pedestrian'][idx],
            five=f,dominant=[k for k,t in enumerate(f) if abs(t)>=max(map(abs,f))-1.e-9],
            xy=pt['xy'],yaw=pt['yaw'],person=pt['person_xy'][idx],ok=v['ok'])
    p=old['pairs']
    assert sum(v.get('correct',False) for v in p.values())==51
    assert sum(v['kind'] in ('gain','loss') and v.get('correct',False) for v in p.values())==13
    assert sum(v.get('tie',False) for v in p.values())==7
    return dict(groups=summary,exceptions=exceptions,hypothesis=summary['errors']['unified']==8,
       common_steps=sum(v['L'] for v in rows.values()),sample_times=sum(len(v['points']) for v in rows.values()),
       source_pairs=len(p),source_correct=51,source_ties=7,source_gains_and_retention=13,not_estimable=62)

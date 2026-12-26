"""T1253 post-seal decomposition only. No corrected value can enter prediction."""
from t1178_control import *
from t1240_response import resource,M
from t1243_geometry import yaw,orient,hit,first
from t1243_score import cards,decode as native
from t1253_shape import X,B,mmap,sources,path,body_cpu,body_gpu,onset
from t1246_cross import save
import numpy as np,math
COLS='first_x later_x y yaw tilt people nonlinear other_parts full_error body_error'.split()
def five(q,p,model,dev):
    car=np.repeat(q,2,axis=0);centers=p.reshape(-1,2)
    if dev is None:
        from t1179_cold import geometry
        gap=geometry(car,centers,.22,model)
    else:
        from t1179_main import geometry
        gap=geometry(dev,car,centers,np.full(len(car),.22),model)
    gap=gap.reshape(-1,2,5)*1000
    return np.stack([gap.min(2),gap[:,:,0]],axis=2)
def parts(q,u,r,w,dx,model,dev):
    cold=dev is None
    f=q.copy();f[:,0]-=dx
    x=q.copy();x[:,0]=r[:,0]
    y=q.copy();y[:,1]=r[:,1]
    turn=q.copy();tilt=q.copy()
    if cold:
        from t1179_cold import ang
        theta=np.array([ang(b)-ang(a) for a,b in zip(q,r)])
    else:theta=yaw(r)-yaw(q)
    turn[:,3:7]=orient(q,theta,cold)
    tilt[:,3:7]=orient(r,-theta,cold)
    feat=np.concatenate([y,turn,tilt,q]);obs=np.concatenate([u,u,u,w])
    component=(body_cpu(feat,obs) if cold else body_gpu(feat,obs)).reshape(4,len(q),2)
    env=five(np.concatenate([f,x,r]),np.concatenate([u,u,w]),model,dev).reshape(3,len(q),2,2)
    return env,component
def pack(pred,real,u,w,cold):
    if cold:
        dx=pred[:,0]-real[:,0]
        if len(dx)>101:dx[101:]=dx[100]
    else:
        t=np.minimum(np.arange(len(real)),100)
        dx=np.subtract(pred[t,0],real[t,0])
    return pred,u,real,w,dx
def merge(batch,model,dev):
    joined=[np.concatenate(g) for g in zip(*batch)]
    env,comp=parts(*joined,model,dev)
    offset=0;out=[]
    for b in batch:
        nxt=offset+len(b[0])
        out.append((env[:,offset:nxt].copy(),comp[:,offset:nxt].copy()))
        offset=nxt
    assert offset==env.shape[1]
    return out
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=sources(tag);packet=mmap(out/(tag+'_PACKET.npy'));model=load(M)
    result={}
    for j in range(0,len(jobs),4):
        resource(out);stage=[];meta=[]
        for job,idx,start in jobs[j:j+4]:
            i,n,N,event,q,w,_,_,_=native(job,cold)
            L=len(w);v=path(src,i,idx,L,cold)
            u=packet[start:start+L,:,:2]
            stage.append(pack(v,q[:-1],u,w,cold));meta.append((n,N,event,L))
        for (n,N,event,L),r in zip(meta,merge(stage,model,None) if cold else stage):
            result[n]=(N,event,L,r)
    return result
def gpu(rows,out):
    from t1179_main import Device
    dev=Device();m=load(M);names=sorted(rows)
    for j in range(0,len(names),14):
        resource(out);ns=names[j:j+14]
        batch=merge([rows[n][3] for n in ns],m,dev)
        for n,raw in zip(ns,batch):rows[n]=(*rows[n][:3],raw)
def series(whole,body,env,component,cold):
    fm,xm,rm=env[:,:,:,0];fb,xb,rb=env[:,:,:,1]
    if cold:
        delta=whole-rm;body_error=body-rb
        values=[body-fb,fb-xb]+[body-w for w in component]
        cross=body_error-sum(values)
        switch=(whole-body)-(rm-rb)
        arr=np.stack([*values,cross,switch,delta,body_error],axis=2)
    else:
        arr=np.empty((*whole.shape,10))
        arr[:,:,:2]=-np.diff(np.stack((body,fb,xb),axis=2),axis=2)
        arr[:,:,2:6]=body[:,:,None]-component.transpose(1,2,0)
        arr[:,:,8]=np.subtract(whole,rm);arr[:,:,9]=np.subtract(body,rb)
        arr[:,:,6]=arr[:,:,9]-arr[:,:,:6].sum(2)
        arr[:,:,7]=arr[:,:,8]-arr[:,:,9]
    assert np.max(abs(arr[:,:,:8].sum(2)-arr[:,:,8]))<=1.e-9
    return arr
def endpoint(a,j,cold):
    t=a[:j];end=t[-1];e=float(end[8])
    def half(f):return bool(abs(e)>1.e-10 and e*f>0 and 2*abs(f)>=abs(e))
    val=abs(end[:8])
    return dict(values=end.tolist(),full_onset=onset(t[:,8],cold),long_onset=onset(t[:,0]+t[:,1],cold),
        first_half=half(end[0]),long_half=half(end[0]+end[1]),later_half=half(end[1]),
        cancel=bool(min(abs(end[0]),abs(end[1]))>1.e-10 and end[0]*end[1]<0.),
        largest=[COLS[i] for i,y in enumerate(val) if y>=max(val)-1.e-10])
def arm(v,t,row,whole,body,cold):
    N,event,L,(env,component)=row
    assert N==t['actual'] and event==t['event'] and L==min(v['T'],N)==t['common']
    a=series(whole,body,env,component,cold)
    gaps=[whole,*env[:,:,:,0]]
    target=[event,N] if N==L and event!='none' else ['none',0]
    events=[hit(g,cold) for g in gaps]
    assert events[3]==target and events[0]==(v['event'] if L==v['T'] else ['none',0])
    warnings=[first(g<50.,cold) for g in gaps]
    safe=[not any(f) and not e[1] for f,e in zip(warnings,events)]
    # Report observed interval indicators through exactly L, including the last step.
    end=L if event!='none' or v['event'][0]!='none' else int(whole.min(1).argmin())+1
    who=t['role'];assert end==t['anchor'] and who in (0,1)
    assert abs(a[end-1,who,8]-t['windows']['0']['error_mm'])<=1.e-9
    assert t['contact_error'][1]==(event!=v['event'][0])
    points={str(end-h):a[end-h-1,who].tolist() for h in (0,1,10,50,100) if h<end}
    for j in [101,v['command']+1 if v['command'] else None]:
        if j and j<=L:points[str(j)]=a[j-1,who].tolist()
    endpoints=[endpoint(a[:,i],end,cold) for i in (0,1)]
    result=dict(valid=True,N=N,L=L,actual=event,full_pred=v['event'][0],full_error=t['contact_error'][1],
        command=v['command'],anchor=end,role=who,events=events,first50=warnings,safe=safe,roles=endpoints,
        selected=points,gaps=[g[end-1].tolist() for g in gaps],minima=[g.min(0).tolist() for g in gaps],
        projection_before_first_command=bool(v['command'] and end<=v['command']))
    return result,a
def references(old,cold):
    # Record the actual frozen gates without using counterfactual geometry for Q, support or policy claims.
    f=old['pairs'];z=old['registered'];sq=old['squares']
    primary=[v for v in f.values() if v['complete']]
    reg=[v for v in z.values() if v['complete'] and min(v['actual']['length'])>=100]
    inter=[v for v in sq.values() if v['valid']]
    ordered={k:v for k,v in z.items() if v['valid'] and v['actual']['s']}
    def right(rows):
        if cold:return sum(r['right'][1] for r in rows)
        return int(np.count_nonzero([r['right'][1] for r in rows]))
    def safe(rows):return sum(v['actual']['s']==v['s'][1]!=0 for v in rows)
    loss={k:dict(names=v['names'],s=v['actual']['s'],G=v['truth'],proxy=v['G'][1],supported=v['supported'],
                 conflict=v['actual']['conflict'],prox=v['actual']['prox'],mm=[old['arms'][n]['mm'] for n in v['names']])
          for k,v in ordered.items() if v['kind']=='loss'}
    return dict(primary=[right(primary),len(primary)],registered=[right(reg),len(reg)],interaction=[right(inter),len(inter)],
        missing=[sum(not v['valid'] for v in col.values()) for col in [f,z,sq]],
        protected=loss,strata={kind:safe([r for r in ordered.values() if r['kind']==kind]) for kind in ['gain','loss','collision']},
        primary_s=safe(primary),reg_s=safe(ordered.values()),support=sum(v['supported'] for v in ordered.values()),
        false_permits=sum(v['permit'][1] for v in old['arms'].values() if v['valid']),
        conflicts=sum(v['actual']['conflict'] for v in ordered.values()),
        main_wrong=sorted(k for k,v in f.items() if v['complete'] and not v['right'][1]),
        interaction_wrong=sorted(k for k,v in sq.items() if v['valid'] and not v['right'][1]),
        focus={k:f[k]['names'] for k in ['12','120','133']})
def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    index=load(out/(tag+'.json'))['index'];bd=sources(tag)[2];pkt=mmap(out/(tag+'_PACKET.npy'))
    old=load(X/(name+'.json'))['data'];book=cards(src);jobs=[];data={}
    for n,v in sorted(index.items()):
        assert old['arms'][n]['valid']==v['valid']
        if not v['valid']:
            data[n]=dict(valid=False);continue
        k,folder=src['tasks'][n];assert v['k']==k
        jobs.append(((v['i'],n,k,folder,book[n],v['T']),v['index'],v['start']))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu(rows,out)
    total=sum(v[2] for v in rows.values());arr=np.empty((total,2,10));pos=0;ticks=0
    for j,((i,n,k,*_),idx,start) in enumerate(jobs):
        if j%32==0:resource(out)
        y=rows.pop(n);L=y[2]
        u,a=arm(index[n],old['arms'][n],y,bd[i,:L,:,0],pkt[start:start+L,:,2],cold)
        u['start']=pos;data[n]=u;arr[pos:pos+L]=a;pos+=L;ticks+=100*k+y[0]
    assert not rows and pos==total==old['projection_steps'] and ticks==old['ticks']
    return dict(arms=data,steps=total,ticks=ticks,columns_mm=COLS,versions=['P','F','X','R'],reference=references(old,cold)),save(out,name+'_SERIES',arr)
def collect(d):
    a={n:v for n,v in d['arms'].items() if v['valid']}
    errors={n:v for n,v in a.items() if v['full_error']}
    def count(pool):
        vals=[v['roles'][v['role']] for v in pool.values()]
        wt={key:sum(x[key] for x in vals) for key in ['first_half','later_half','long_half','cancel']}
        largest={k:sum(k in x['largest'] for x in vals) for k in COLS[:8]}
        mean=[math.fsum(abs(x['values'][j]) for x in vals)/len(vals) for j in range(10)]
        return dict(n=len(vals),criteria=wt,largest=largest,mean_abs=mean,
             half_by_first=sum((x['full_onset'][1] or 10**6)<=101 for x in vals))
    def metrics(pool,mode):
        def eq(v,j):
            if mode=='role':return v['events'][j][0]==v['events'][3][0]
            if mode=='clock':return v['events'][j]==v['events'][3]
            if mode=='safe':return v['safe'][j]==v['safe'][3]
            return bool(v['first50'][j][mode])==bool(v['first50'][3][mode])
        sets=[{n for n,v in pool.items() if eq(v,j)} for j in range(3)]
        return dict(correct=[len(g) for g in sets],fixed=[sorted(g-sets[0]) for g in sets[1:]],
                    lost=[sorted(sets[0]-g) for g in sets[1:]])
    def row(pool):
        ans={name:metrics(pool,k) for k,name in [('role','role'),('clock','exact'),('safe','safe'),(0,'front50'),(1,'rear50')]}
        ans['permit']=[sorted(n for n,v in pool.items() if v['safe'][j] and not v['safe'][3]) for j in range(3)]
        ans['endpoint']=count(pool)
        return ans
    allrows=row(a);six=row(errors)
    previous={n:v for n,v in a.items() if not v['full_error']}
    remaining=row(previous)
    gates=dict(half=six['endpoint']['criteria']['first_half']==6,restore=six['role']['correct'][1]==6,
       keep=not allrows['role']['lost'][0] and not remaining['role']['lost'][0],
       keep50=not allrows['front50']['lost'][0] and not allrows['rear50']['lost'][0],
       no_added_permits=not set(allrows['permit'][1])-set(allrows['permit'][0]))
    return dict(all=allrows,errors=six,other=remaining,missed=len(d['arms'])-len(a),
        keys=sorted(errors),hypothesis=all(gates.values()),checks=gates,actor_authorized=False,reference=d['reference'])
def audit(d,s):
    allvalid=[(n,v) for n,v in d['arms'].items() if v['valid']]
    assert len(allvalid)==610 and s['missed']==62
    assert sum(v['L'] for _,v in allvalid)==d['steps']==545173
    assert d['ticks']<=610*1800 and not s['actor_authorized']
    assert d['reference']['primary']==[159,170] and d['reference']['registered']==[397,404]
    assert d['reference']['interaction']==[52,58] and d['reference']['missing']==[20,42,6]
    assert len(d['reference']['protected'])==4 and d['reference']['support']==2
    assert d['reference']['strata']==dict(gain=9,loss=4,collision=42)
    assert d['reference']['primary_s']==24 and d['reference']['reg_s']==55 and not d['reference']['false_permits']
    for k,target,count in [('all',None,610),('errors',True,6),('other',False,604)]:
        z=s[k];pool=[(n,v) for n,v in allvalid if target is None or (v['full_pred']!=v['actual'])==target]
        assert len(pool)==count==z['endpoint']['n']
        roles=np.array([[e[0] for e in v['events']] for n,v in pool])
        times=np.array([[e[1] for e in v['events']] for n,v in pool])
        warnings=np.array([v['first50'] for n,v in pool])>0
        safe=~warnings.any(2)&(times==0)
        for col,raw in [('role',roles),('exact',times),('front50',warnings[:,:,0]),('rear50',warnings[:,:,1]),('safe',safe)]:
            valid=raw[:,:3]==raw[:,3:4]
            if col=='exact':valid&=roles[:,:3]==roles[:,3:4]
            assert valid.sum(0).tolist()==z[col]['correct']
            for j in (1,2):
                for field,mask in [('fixed',valid[:,j]&~valid[:,0]),('lost',valid[:,0]&~valid[:,j])]:
                    assert sorted(pool[i][0] for i in np.flatnonzero(mask))==z[col][field][j-1]
        assert [int(v) for v in (safe[:,:3]&~safe[:,3:4]).sum(0)]==list(map(len,z['permit']))
        u=np.array([v['roles'][v['role']]['values'] for n,v in pool]);delta=u[:,8]
        assert np.max(abs(u[:,:8].sum(1)-delta))<1.e-9
        for col,value in [('first_half',u[:,0]),('later_half',u[:,1]),('long_half',u[:,:2].sum(1))]:
            test=(abs(delta)>1.e-10)&(np.sign(delta)==np.sign(value))&(abs(value)>=abs(delta)*.5)
            assert int(test.sum())==z['endpoint']['criteria'][col]
    assert s['hypothesis']==all(s['checks'].values())

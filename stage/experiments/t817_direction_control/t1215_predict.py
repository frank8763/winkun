"""Translation replicas, forecast-only access."""
from t1178_control import *
from t1178_engine import vehicle,apply
import t1179_cold as cold
import t1179_main as hot
import re,math,threading,itertools
from concurrent.futures import ThreadPoolExecutor
import mujoco as mj
from mujoco import rollout
import numpy as np
OLD=R/'t1184_wheel_constraint'
SIDES=['01','02','03','12','13','23']
WORK=(8,9,10,11,12,13,15)
tls=threading.local()
def signature(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def extract(stream,k,ind):
    if k==6:next(stream)
    rows=[]
    for i in range(6):
        line=next(stream)
        if ind:
            packet,=re.findall(rb'"packet"\s*:\s*(\[[^\]]+\])',line)
        else:packet=line.split(b'"packet":',1)[1].split(b']',1)[0]+b']'
        rows.append(json.loads(packet))
    if ind:
        a,=re.findall(rb'"command"\s*:\s*\{[^}]*?"a"\s*:\s*(\[[^\]]+\])',line)
    else:a=line.split(b'"command":',1)[1].split(b'"a":',1)[1].split(b']',1)[0]+b']'
    act=json.loads(a);h=np.array(rows)
    assert h.shape==(6,120) and np.isfinite(h).all() and len(act)==2 and max(map(abs,act))<=1
    assert np.max(abs(h[:,112]-1+np.arange(k-5,k+1)/9))<3e-7
    return rows,act,[signature(rows),signature(act)]
def init(pool,model):
    c=next(pool);os.sched_setaffinity(0,{c})
    assert os.sched_getaffinity(0)=={c}
    tls.model=model;tls.d=mj.MjData(model);tls.core=c
def integrate(row,lim,ind):
    m,d=tls.model,tls.d
    assert os.sched_getaffinity(0)=={tls.core}
    mj.mj_resetData(m,d)
    k=9-len(row['actions']);L=(9-k)*100
    d.time=k/5
    d.qpos[:]=0;d.qvel[:]=0;d.ctrl[:]=0
    d.qpos[:13]=row['wheel']['q'];d.qvel[:12]=row['wheel']['v']
    assert m.na==0 and mj.mj_stateSize(m,mj.mjtState.mjSTATE_FULLPHYSICS)==1+m.nq+m.nv
    control=[]
    for u in row['actions']:
        apply(d,u,lim,ind)
        control.append(d.ctrl.copy())
    u=np.repeat(np.array(control),100,axis=0)
    out=np.empty((9,L+1,13))
    if ind:
        for i,xy in enumerate(itertools.product((-3.5,-2.5,-1.5),(-1.,0.,1.))):
            x=np.r_[k/5,xy,row['wheel']['q'][2:],np.zeros(m.nq-13),row['wheel']['v'],np.zeros(m.nv-12)]
            y,_=rollout.rollout(m,d,x,u,initial_warmstart=np.zeros(m.nv))
            assert y.shape[1]==L and abs(y[0,-1,0]-1.8)<1e-10 and not d.warning.number.any()
            out[i,0]=x[1:14];out[i,1:]=y[0,:,1:14]
            out[i,:,:2]-=xy
    else:
        xx=np.empty(1+m.nq+m.nv)
        mj.mj_getState(m,d,xx,mj.mjtState.mjSTATE_FULLPHYSICS)
        xx=np.tile(xx,(9,1));idx=np.arange(9)
        xx[:,1]=idx//3-3.5;xx[:,2]=idx%3-1.
        y,_=rollout.rollout(m,d,xx,u[None],initial_warmstart=np.zeros((9,m.nv)))
        assert y.shape[:2]==(9,L) and np.max(abs(y[:,:,0]-(np.arange(1,L+1)*.002+k/5)))<1e-10
        assert not d.warning.number.any()
        out[:,0]=xx[:,1:14];out[:,1:]=y[:,:,1:14]
        out[:,:,:2]-=xx[:,None,1:3]
    assert np.isfinite(out).all() and out[:,:,3].min()>.9
    return out,tls.core
def ballot(first,H,ind):
    if ind:
        a=[[v if 0<v<=H else H+1 for v in z] for z in first]
        f=sum(x<=y and x<=H for x,y in a);r=sum(y<x for x,y in a)
        tie=sum(x==y and x<=H for x,y in a)
        def med(col):
            v=sorted(col)[4]
            return v if v<=H else 0
        clock=med(map(min,a));parts=[med(c) for c in zip(*a)]
    else:
        z=np.array(first);z=np.where((z>0)&(z<=H),z,H+1)
        j=z.min(axis=1)
        win=np.bincount(z[j<=H].argmin(axis=1),minlength=2)
        f,r=win.tolist();tie=int(((z[:,0]==z[:,1])&(j<=H)).sum())
        times=np.partition(np.c_[j,z],4,axis=0)[4]
        clock,*parts=np.where(times<=H,times,0).tolist()
    assert (clock>0)==(f+r>=5)
    return dict(first=clock,per_role=parts,front=f,rear=r,ties=tie,p=(f+r)/9,
                event='none' if f+r<5 else 'front' if f>=r else 'rear')
def project(q,rows,model,dev):
    n,N,T,_=q.shape;L=T-1
    assert N==9 and L in (300,400)
    if dev is None:
        flat=q[:,:,:-1].reshape(-1,13)
        gaps=[]
        for j in range(2):
            people=np.vstack([cold.centers(row,track,j) for row,bank in zip(rows,q) for track in bank])
            gaps.append(cold.geometry(flat,people,.22,model).min(1))
        return np.column_stack(gaps).reshape(n,9,L,2)
    v=np.array([row['people'] for row in rows])
    xy=v[:,None,:,:2]+v[:,None,:,2:]*(np.arange(1,T)[None,:,None,None]/500)
    pts=hot.rotate(xy,hot.yaw(q[:,0,0])[:,None,None])
    pts=np.broadcast_to(pts[:,None],(n,9,L,2,2)).reshape(-1,2)
    poses=np.repeat(q[:,:,:-1].reshape(-1,13),2,axis=0)
    return hot.geometry(dev,poses,pts,np.full(len(pts),.22),model).min(1).reshape(n,9,L,2)

def describe(q,d,r,ind):
    L=len(q[0])-1
    if ind:
        first=[[cold.hit(col) for col in a.T] for a in d]
        minimum=[[float(min(col)) for col in a.T] for a in d]
    else:
        first=np.where((d<=0).any(1),(d<=0).argmax(1)+1,0).tolist()
        minimum=d.min(1).tolist()
    row=dict(input=r['input'],a=r['actions'][0],members=first,minimum=minimum,last=d[:,-1].tolist(),
             h300=ballot(first,300,ind))
    if L==400:
        vote=ballot(first,400,ind);row['h400']=vote;hit=vote['first']
        mask=np.ones((400,2))
        if hit:mask[hit-1,int(vote['event']=='rear')]=0.
        end=hit or L
        if ind:
            avg=sum(q)/9
            avg[:,3:7]/=np.sqrt((avg[:,3:7]**2).sum(1))[:,None]
            p=[cold.centers(r,avg,j) for j in range(2)]
            t,_,ten,head=cold.returns(avg,r,mask,p)
            goal=complex(*r['goal'])
            progress=[float(80*(abs(goal)-abs(goal-cold.in_plane([u[0],u[end]])[-1]))) for u in q]
            Q=math.fsum(ten)
        else:
            avg=q.mean(0)
            avg[:,3:7]/=np.linalg.norm(avg[:,3:7],axis=1,keepdims=True)
            people=np.asarray(r['people']);xy=people[None,:,:2]+np.arange(1,401)[:,None,None]*.002*people[None,:,2:]
            p=hot.rotate(xy,hot.yaw(avg[0]))
            t,_,ten,head=hot.value(avg,mask,r,p)
            goal=np.array(r['goal'])
            loc=hot.rotate(q[:,end,:2],-hot.yaw(q[:,0]))
            progress=(80*(np.linalg.norm(goal)-np.linalg.norm(goal-loc,axis=1))).tolist()
            Q=float(np.sum(ten))
        assert t==end and len(ten)==10 and ten[5]==(-12. if hit else 0.)
        row.update(ten=ten,head=head,tail=ten[0]-head,Q=Q,L=end,member_P=progress)
    return row
def contrasts(arms,blocks,ind):
    def vector(a):return a['ten']+[a['head'],a['tail'],a['Q']]
    pairs={};inter={}
    if ind:
        def sub(x,y):return [float(b-a) for a,b in zip(x,y,strict=True)]
        for k,ns in blocks.items():
            for lo,hi in itertools.combinations(range(4),2):
                pairs[k+':'+str(lo)+str(hi)]=sub(vector(arms[ns[lo]]),vector(arms[ns[hi]]))
            inter[k]=sub(pairs[k+':01'],pairs[k+':23'])
    else:
        M=np.array([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])
        z=M@np.array([[vector(arms[n]) for n in ns] for ns in blocks.values()])
        for k,v in zip(blocks,z,strict=True):
            inter[k]=v[6].tolist()
            pairs.update({k+':'+side:a.tolist() for side,a in zip(SIDES,v[:6],strict=True)})
    return dict(pairs=pairs,inter=inter)
def predict(role,out):
    k=int(role[-1]);ind=role.startswith('COLD')
    assert not (out/'CHECK_START.json').exists() and not (out/'INDEPENDENT_START.json').exists()
    if k==6:assert load(out/'CHECK5.json')['status']=='K5_LOCKED'
    if ind:assert not (out/f'MAIN{k}_START.json').exists()
    else:assert (out/f'COLD{k}.json').exists()
    src=load(out/'REGISTRATION.json')['source']
    model,lim=vehicle();assembly=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    dev=None if ind else hot.Device()
    r=load(OLD/(role+'.json'))['findings'];names=sorted(r);assert names==sorted(src['files'])
    arms={};workers=set();used=0;h=hashlib.sha256()
    with ThreadPoolExecutor(max_workers=7,initializer=init,initargs=(iter(WORK),model)) as pool:
        for i in range(0,len(names),14):
            health();assert not (out/'STOP').exists()
            ns=names[i:i+14];batch=[]
            for n in ns:
                with (ROOT/src['files'][n]).open('rb') as stream:
                    v,a,sig=extract(stream,k,ind)
                item=r[n]
                assert item['input']==sig and item['goal']==[10*t for t in v[-1][51:53]]
                assert item['previous']==v[-1][117:119] and item['actions'][0]==np.asarray(a,'f4').tolist()
                assert len(item['actions'])==9-k and len(item['people'])==2
                batch.append(item)
            jobs=[pool.submit(integrate,row,lim,ind) for row in batch]
            data,cores=zip(*(f.result() for f in jobs))
            workers.update(cores)
            q=np.stack(data);used+=len(batch)*9*(900-100*k)
            h.update(q.tobytes())
            d=project(q,batch,assembly,dev)
            assert np.isfinite(d).all()
            for n,bank,g,row in zip(ns,q,d,batch,strict=True):arms[n]=describe(bank,g,row,ind)
            if i%140==0:print(role,len(arms),used,flush=True)
    assert len(arms)==572 and used==572*9*(900-100*k)
    contrasts5=contrasts(arms,src['blocks'],ind) if k==5 else {}
    finish(out,role,'TRANSLATED_FORECAST',read_other=False,labels_read=False,internal_steps=used,
           cores=sorted(workers),engine_sha=h.hexdigest(),pred=dict(arms=arms,**contrasts5))

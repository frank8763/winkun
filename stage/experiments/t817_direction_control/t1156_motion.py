"""T1156 corrected synthetic motion kernels. The only input route is generated fixtures."""
import itertools,math,os
from collections import Counter
import numpy as np
from t1156_io import x,O,R,check,run,retired,locks,get,arrays,write,load,BASE
from t1093_gpu import UUID,smi

def features(hist,a):
    assert hist.shape==(6,120) and a.shape==(2,)
    u,v,z=hist[-1,53:56];w=2*z;d,s=hist[-1,117:119]
    drive,b=a;k=drive**2
    h=np.r_[(hist[:,54:56]*[1,2]).ravel(),s,s*u,s*d*d,v*u,w*u,hist[:,118].mean()]
    f=np.r_[h,b,u*b,k*b,k*s,k*v,k*w]
    assert h.shape==(18,) and f.shape==(24,)
    return f

def rotation(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s],[s,c]])

def track(hist):
    assert hist.shape==(6,120)
    th=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
    rays=np.stack((np.cos(th),np.sin(th)),1)
    theta=np.zeros(6);off=np.zeros((6,2));v=hist[:,53:55];w=hist[:,55]*2
    for k in reversed(range(5)):
        theta[k]=theta[k+1]-.1*(w[k]+w[k+1])
        off[k]=off[k+1]-.1*(rotation(theta[k])@v[k]+rotation(theta[k+1])@v[k+1])
    groups=[[],[]]
    for k,p in enumerate(hist):
        d=p[:48]*6
        for side in [-1,1]:
            ids=np.flatnonzero((side*th>0)&(d>0)&(d<1.5))
            if len(ids)<2:continue
            a,b=(d[j]*rays[j] for j in [ids[0],ids[-1]])
            chord=b-a;length=np.linalg.norm(chord)
            if not 1e-6<length<=.44001:continue
            mid=(a+b)*.5;normal=np.array([-chord[1],chord[0]])/length
            pt=mid+np.sign(mid@normal)*math.sqrt(max(0,.22**2-length**2/4))*normal+[.48,0]
            groups[int(pt[0]<.15)].append((k,side,rotation(theta[k])@pt+off[k]))
    ans=np.zeros((2,5))
    for role,seq in enumerate(groups):
        if len(seq)<2 or len({i for i,s,z in seq})!=len(seq) or len({s for i,s,z in seq})!=1:continue
        t=np.array([i-5 for i,s,z in seq])*.2;dt=t-t.mean()
        p=np.stack([z for i,s,z in seq]);slope=dt@p/(dt@dt)
        ans[role]=np.r_[1,p.mean(0)-slope*t.mean(),slope]
    return ans

def freeze(data):
    h=data['history'];a=data['actions'];fam=data['family']
    assert h.shape==(32,6,120) and a.shape==(288,2)
    assert np.array_equal(fam,np.repeat(np.arange(32),9)) and np.array_equal(data['arm'],np.tile(np.arange(9),32))
    f=np.stack([features(h[i],act) for i,act in zip(fam,a)])
    person=np.stack([track(z) for z in h])[fam]
    flip=h.copy();flip[:,:,[54,55,118]]*=-1
    assert np.max(abs(f+np.stack([features(flip[i],act*[1,-1]) for i,act in zip(fam,a)])))<1e-12
    bad=h.copy();bad[:,:,48:53]=193.;bad[:,:,56:117]=-77.;bad[:,:,119]=9.
    assert np.array_equal(f,np.stack([features(bad[i],act) for i,act in zip(fam,a)]))
    assert np.array_equal(np.stack([track(z) for z in bad])[fam],person)
    assert np.array_equal(person[::9,:,0].astype(int)[:5],[[1,1],[1,0],[0,1],[0,0],[0,0]])
    return dict(X=f,track=person,ego=h[fam,-1,53:56]*[1,1,2],family=fam)

def labels(d,ego):
    raw=d['raw_n'];n=np.minimum(raw,300);event=np.where(raw<=300,d['who'],0)
    m=n-(event!=0).astype(int)
    p=d['pose'];a=p[:,0,2:3];dt=np.arange(1,301)/500
    mask=np.arange(1,301)<=m[:,None]
    delta=p[:,1:]-p[:,:1];lat=delta[:,:,1]*np.cos(a)-delta[:,:,0]*np.sin(a)
    yaw=np.arctan2(np.sin(delta[:,:,2]),np.cos(delta[:,:,2]))
    y=(np.stack([lat,yaw],2)-ego[:,None,1:]*dt[None,:,None])*1000
    y[~mask]=0.;err=float(np.max(abs(y-d['oracle'])))
    assert err<1e-8 and np.any(mask & (abs(delta[:,:,2])>6))
    first=np.empty((len(n),2),int)
    for r in (0,1):
        broken=(d['gap'][:,:,r]<.05)&(np.arange(1,301)<=n[:,None])
        blank=np.where(n==300,0,np.where((event!=0)&(event!=r+1),-3,-2))
        first[:,r]=np.where(d['prior'][:,r],-1,np.where(broken.any(1),broken.argmax(1)+1,blank))
    types=np.where(event>0,event,np.where(n==300,0,3))
    assert set(m)>={0,99,100,299,300} and set(types)=={0,1,2,3}
    return dict(y=y,mask=mask,meta=np.column_stack((n,m,types,first))),err

class Cache:
    def __init__(self,solver):
        self.solver=solver;self.count=0;self.items={}
    def fetch(self,key,make):
        if key in self.items:return self.items[key]
        if self.count>=64:raise OverflowError('solve limit')
        self.count+=1
        self.items[key]=self.solver(*make())
        return self.items[key]

def fit(g,stack,v,z):
    locks(stack)
    checks=0
    def guard():
        nonlocal checks
        check(g);g.check(True)
        assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
        checks+=1
    guard();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    guard()
    def vec(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    def solve(M,C):
        assert M.is_cuda and C.shape==(M.shape[0],2)
        return t.cholesky_solve(C,t.linalg.cholesky(M))
    book=Cache(solve);hits=0;basis=vec(np.maximum(0,1-abs(np.arange(1,301)[:,None]/100-np.arange(1,4))))
    fam=v['family'];y=vec(z['y']);valid=vec(z['mask'])
    out={};path=np.zeros((288,3,301,2))
    train=np.arange(32)[None,:]!=np.arange(32)[:,None];out['train']=train
    for mid,(tag,w) in enumerate([('H',18),('A',24)],1):
        xx=vec(v['X'][:,:w]);grams=[];rhs=[]
        for k in range(32):
            check(g)
            idx=slice(k*9,(k+1)*9)
            X=(basis[None,:,:,None]*xx[idx,None,None,:]).reshape(9,300,3*w)
            X=(X*valid[idx,:,None]).flatten(0,1)
            grams.append(X.T@X/100);rhs.append(X.T@y[idx].reshape(-1,2)/100)
        grams=t.stack(grams);rhs=t.stack(rhs);coefs=[];scales=[]
        for k in range(32):
            check(g)
            if k%8==0:guard()
            ids=t.as_tensor(train[k],device='cuda')
            scale=xx[t.as_tensor(fam!=k,device='cuda')].square().mean(0).sqrt().clamp_min(1e-8)
            factor=scale.repeat(3)
            def system():
                mat=grams[ids].sum(0)/factor[:,None]/factor[None,:]
                return mat+t.eye(3*w,device='cuda',dtype=t.float64),rhs[ids].sum(0)/factor[:,None]
            key=(k,tag);beta=book.fetch(key,system)
            assert book.fetch(key,None) is beta and t.isfinite(beta).all();hits+=1
            scales.append(scale);coefs.append(beta)
            knots=(xx[k*9:k*9+9]/scale)@beta.reshape(3,w,2).permute(1,0,2).reshape(w,6)
            path[k*9:k*9+9,mid,1:]=(basis@knots.reshape(9,3,2)).cpu().numpy()
        out[tag+'_coeff']=t.stack(coefs).cpu().numpy();out[tag+'_scale']=t.stack(scales).cpu().numpy()
    assert book.count==len(book.items)==hits==64
    try:book.fetch((32,'A'),None)
    except OverflowError:pass
    else:raise AssertionError('unbounded')
    assert book.count==64
    guard();out['motion']=path
    return out,dict(solves=book.count,cache_hits=hits,overflow_rejected=True,peak_bytes=t.cuda.max_memory_allocated(),gpu_checks=checks,gpu_uuid=UUID)

def onset(gap,post):
    flag=(gap<50) if post else (gap<=0)
    return np.where(flag.any(-1),flag.argmax(-1)+1,0)
def timing(first,actual):
    # -2 unavailable, -1 no hit, 0 late, 1 early by >1 step, 2 timely within one.
    return np.select([first<0,first==0,first>actual,first<actual-1],[-2,-1,0,1],default=2)
def distances(v,z,path):
    clock=np.arange(301)/500
    car=np.zeros((288,3,301,3));car[:]=clock[None,None,:,None]*v['ego'][:,None,None,:]
    car[:,:,:,1:]+=path/1000
    data=np.zeros((288,3,2,4))
    for role in [0,1]:
        obs=v['track'][:,role];p=obs[:,None,1:3]+clock[1:,None]*obs[:,None,3:]
        for offset in [0,1]:
            pose=car[:,:,offset:offset+300];a=pose[:,:,:,2];dx,dy=(p[:,None]-pose[:,:,:,:2]).transpose(3,0,1,2)
            u=abs(np.cos(a)*dx+np.sin(a)*dy);vv=abs(np.cos(a)*dy-np.sin(a)*dx)
            body=np.hypot(np.maximum(u-.43,0),np.maximum(vv-.27,0))
            tire=np.hypot(np.maximum(abs(u-.3)-.12,0),np.maximum(vv-.305,0))
            gap=(np.minimum(body,tire)-.22)*1000
            data[:,:,role,offset]=onset(gap,offset)
            data[:,:,role,offset+2]=gap[np.arange(288)[:,None],np.arange(3),z['meta'][:,0,None]-1]
        data[obs[:,0]==0,:,role,:]=[-1,-1,0,0]
    return data

def scoring(z,motion):
    values=[]
    for k in range(32):
        for a,b in itertools.combinations(range(9),2):
            i=k*9+a;j=k*9+b
            row=[k,a,b,int(a in (0,5,6,7,8) and b in (0,5,6,7,8))]
            for dim in [0,1]:
                diff=z['y'][i,99,dim]-z['y'][j,99,dim]
                est=motion[i,2,100,dim]-motion[j,2,100,dim]
                row.append(-2 if min(z['meta'][i,1],z['meta'][j,1])<100 else -1 if abs(diff)<=1e-7 else int(diff*est>0 and abs(est)>1e-7))
            values.append(row)
    return np.asarray(values)

def record(g,stack):
    inp=get('INPUTS');assert retired(inp)==retired(get('INPUT_START'))
    assert not (O/'START.json').exists()
    assert x.sha(O/'PACKETS.npz')==inp['packets']
    write('START',dict(reg=x.sha(O/'REGISTRATION.json'),inputs=x.sha(O/'INPUTS.json'),**BASE,**x.identity()))
    v=freeze(load('PACKETS'));features=arrays('FEATURES',v)
    assert x.sha(O/'LABELS.npz')==inp['labels']
    z,err=labels(load('LABELS'),v['ego'])
    fitdata,info=fit(g,stack,v,z);check(g)
    mm=distances(v,z,fitdata['motion']);pairs=scoring(z,fitdata['motion'])
    assert pairs.shape==(1152,6) and int(pairs[:,3].sum())==320
    assert onset(np.array([.1,0.,-.1]),False)==2 and onset(np.array([50.,49.999]),True)==2
    assert onset(np.array([50.,50.001]),True)==0
    assert np.array_equal(timing(np.array([-1,0,297,298,299,300]),299),[-2,-1,1,2,2,0])
    clocks=timing(mm[:,:,:,0],z['meta'][:,0,None,None])
    clocks=np.where(z['meta'][:,2,None,None]==np.array([1,2]),clocks,-3)
    for bad in [{('missing','front'):1},{'bad':float('nan')}]:
        try:x.dumps(bad)
        except (TypeError,ValueError):pass
        else:raise AssertionError('invalid JSON accepted')
    def statistic(values):
        return dict(status='OK',n=len(values),value=float(np.mean(values))) if len(values) else dict(status='NOT_ESTIMABLE',n=0,value=None)
    empty=statistic(pairs[pairs[:,0]<0,4]);assert empty['value'] is None
    assert (pairs[:,4:]==-1).any() and (pairs[:,4:]==-2).any()
    assert np.max(abs(fitdata['motion'][7,2]-fitdata['motion'][8,2]))<1e-7
    results=arrays('NUMERIC',dict(**z,**fitdata,events=mm,pairs=pairs,timing=clocks));check(g)
    summary=dict(labels=np.bincount(z['meta'][:,2],minlength=4).tolist(),valid=int(z['mask'].sum()),
        missing=(v['track'][:,:,0]==0).sum(0).tolist(),nodes=z['mask'][:,[99,199,299]].sum(0).tolist(),
        end_without_motion=int((z['meta'][:,1]==0).sum()),pairs=len(pairs),local=int(pairs[:,3].sum()),empty=empty)
    stats=g.stats();stats['gpu']=True
    write('RESULT',dict(status='SYNTHETIC_PRIMARY_ONLY',summary=summary,reg=x.sha(O/'REGISTRATION.json'),
        start=x.sha(O/'START.json'),features=features,numeric=results,oracle_error=err,resources=stats,**info,**BASE,**x.identity()))
    print(summary,err,info)
if __name__=='__main__':run(record)

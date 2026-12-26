"""Forward from past rays only, then score against the isolated synthetic labels."""
import os
import numpy as np
from t1157_io import x,O,check,run,get,retired,write,digest,arrays,BASE,locks
from t1093_gpu import smi,UUID
from t1156_motion import track,onset,timing

def accepted(request,bound):
    expected=dict(producer='T1157',schema='synthetic-crossing-v1',partition='SYNTHETIC_ONLY',
                  clock_us=2000,observation='OBS.npz',sha256=bound)
    if request!=expected:raise ValueError('unregistered source')
    return O/'OBS.npz'
def observation(inp):
    req=inp['obs'];h=req['sha256'];reject=[]
    for name,field,value in [('real','producer','NATIVE'),('old','producer','T1156'),('split','partition','TRAIN'),
                            ('dt','clock_us',200000),('path','observation','../example'),('sha','sha256','x'*64)]:
        try:accepted({**req,field:value},h)
        except ValueError:reject.append(name)
        else:raise AssertionError(name)
    assert len(reject)==6
    p=accepted(req,h);assert not p.is_symlink() and p.resolve()==p and x.sha(p)==h
    with np.load(p,allow_pickle=False) as a:
        assert set(a.files)=={'history','clock'} and np.array_equal(a['clock'],np.tile(np.arange(-500,1,100),(36,1)))
        assert a['history'].dtype==np.float32
        hist=a['history'].astype(float)
    assert hist.shape==(36,6,120) and np.all(np.isfinite(hist))
    assert not hist[:,:,[53,55]].any() and (abs(hist[:,:,54])==.25).all()
    return hist,reject

def forecast(g,stack):
    prev=get('INPUTS');assert retired(prev)==retired(get('INPUT_START'))
    assert prev['start']==digest('INPUT_START') and prev['reg']==digest('REGISTRATION')
    assert not (O/'START.json').exists()
    write('START',dict(inputs=digest('INPUTS'),reg=digest('REGISTRATION'),**x.identity(),**BASE))
    hist,rejected=observation(prev)
    est=np.stack([track(h) for h in hist]);known=est[:,:,0].astype(bool)
    assert est.shape==(36,2,5)
    v=hist[:,-1,54]
    locks(stack);samples=0
    def guard():
        nonlocal samples
        check(g);g.check(True)
        assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
        samples+=1
    guard();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    guard()
    def tensor(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    seconds=t.arange(1,301,dtype=t.float64,device='cuda')/500.
    velocity=tensor(v)[:,None,None]
    def distances(person):
        assert person.shape==(36,2,300,2) and person.is_cuda
        out=[]
        for offset in [.002,0.]:
            dx=person[:,:,:,0].abs()
            dy=(person[:,:,:,1]-velocity*(seconds-offset)).abs()
            body=t.hypot(t.relu(dx-.43),t.relu(dy-.27))
            wheel=t.hypot(t.relu((dx-.3).abs()-.12),t.relu(dy-.305))
            out.append((t.minimum(body,wheel)-.22)*1000.)
        return t.stack(out,dim=2).cpu().numpy()
    def first(gaps):
        return np.stack([onset(gaps[:,:,0],False),onset(gaps[:,:,1],True),onset(gaps[:,:,1],False)],2)
    assert onset(np.array([1.,0.,-1.]),False)==2 and onset(np.array([50.,49.99]),True)==2
    assert onset(np.array([50.,50.01]),True)==0
    pred=distances(tensor(est[:,:,None,1:3])+tensor(est[:,:,None,3:])*seconds[:,None])
    alarm=first(pred)
    pred[~known]=0;alarm[~known]=-1
    guard()
    frozen=arrays('FORECAST',tracks=est,gaps=pred,alarms=alarm)
    write('FROZEN',dict(start=digest('START'),prediction=frozen,rejected=rejected,**x.identity(),**BASE))
    # No labels or cap above this line.
    future=O/'FUTURE.npz'
    assert future.resolve()==future and x.sha(future)==prev['future']
    with np.load(future,allow_pickle=False) as z:
        cap=z['cap'];prior=z['initial_mm']<50
        actual=distances(tensor(z['world']))
    guard()
    hit=first(actual)[:,:,0];index=np.arange(1,301)
    event=np.where((hit>0)&(hit<=cap[:,None]),hit,301)
    firsthit=event.min(1)
    end=np.minimum(firsthit,cap);kind=np.where(firsthit<=300,event.argmin(1)+1,np.where(cap==300,0,3))
    markers=np.zeros((36,2),int)
    for role in [0,1]:
        seen=(actual[:,role,1]<50)&(index<=end[:,None])
        absent=np.where(end==300,0,np.where((kind==1)|(kind==2),-3,-2))
        markers[:,role]=np.where(prior[:,role],-1,np.where(seen.any(1),seen.argmax(1)+1,absent))
    safe=(kind==0)&(markers==0).all(1)
    outcome=np.column_stack([end,kind,markers,safe.astype(int)])
    lead=np.where(kind[:,None]==[1,2],timing(alarm[:,:,0],end[:,None]),-3)
    seen=arrays('SCORED',actual=actual,outcome=outcome,timing=lead)
    summary=dict(labels=np.bincount(kind,minlength=4).tolist(),eligible=known.sum(0).tolist(),
        predicted_contact=(alarm[:,:,0]>0).sum(0).tolist(),predicted_breach=(alarm[:,:,1]>0).sum(0).tolist(),
        wrong_clock_changes=(alarm[:,:,0]!=alarm[:,:,2]).sum(0).tolist(),safe=int(safe.sum()),
        timing=[int((lead==i).sum()) for i in (-3,-2,-1,0,1,2)])
    check(g);stats=g.stats();stats['gpu']=True
    write('RESULT',dict(status='SYNTHETIC_PRIMARY_ONLY',reg=digest('REGISTRATION'),start=digest('START'),
        frozen=digest('FROZEN'),prediction=frozen,scored=seen,summary=summary,gpu_checks=samples,gpu_uuid=UUID,
        peak_bytes=t.cuda.max_memory_allocated(),resources=stats,**x.identity(),**BASE))
    print(summary)
if __name__=='__main__':run(forecast)

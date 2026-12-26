"""T1301A. Only the pending geometry accounting. Never import or score the failed gain."""
from t1300_motion import *
from t1243_geometry import local
A=R/'t1300_axle_yaw'
Z=R/'t1288_ray_boundary'
M96=R/'t1296_half_window'
import gzip,itertools,multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
EPS=1e-10
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        assert scoring
        result=decode(jobs,cold,out)
        pipe.send(('done',result))
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except BaseException:pass
        raise
    finally:pipe.close()
def parallel(out,role,cold,jobs,scoring=False):
    from multiprocessing.connection import wait
    ctx=mp.get_context('spawn')
    cpus=CPUS+([24,25,26,27,28,29,31] if health()['available_memory']>=10*2**30 else [])
    links=[];children=[];ident=[];outcomes={};deadline=time.monotonic()+125
    try:
        for core in cpus:
            p,c=ctx.Pipe()
            proc=ctx.Process(target=child,args=(c,core,out,cold,scoring))
            proc.start();c.close();links.append(p);children.append(proc)
        for core,proc,link in zip(cpus,children,links):
            assert link.poll(max(0.,deadline-time.monotonic()))
            header,me=link.recv()
            assert header=='ready' and me['cpu']==[core] and me['pid']==proc.pid and me['ticks']==ticks(proc.pid)
            put(out/f'{role}_WORKER_{core:02}.json',me);ident.append(me)
        health()
        for j,link in enumerate(links):link.send(jobs[j::len(links)])
        pending=set(links)
        while pending:
            for link in wait(pending,timeout=1.5):
                tag,data=link.recv()
                if tag!='done':raise RuntimeError(data)
                outcomes[links.index(link)]=data;pending.remove(link)
            if time.monotonic()>deadline:raise TimeoutError('worker deadline')
            if pending:health()
        for proc in children:
            proc.join(6);assert proc.exitcode==0
        retire([(m['pid'],m['ticks']) for m in ident])
        return [outcomes[i] for i in range(len(cpus))]
    finally:
        for pipe in links:pipe.close()
        for proc in children:
            if proc.is_alive():proc.terminate()
        for proc in children:proc.join(1.)

def spin(q,cold):
    # Quaternion inverse step, expressed in body axes.
    a=q[:-1,3:7];b=q[1:,3:7]
    if cold:
        s=(a*b).sum(1)
        v=a[:,0:1]*b[:,1:]-b[:,0:1]*a[:,1:]-np.cross(a[:,1:],b[:,1:])
        assert np.min(s)>.9
        r=np.linalg.norm(v,axis=1)
        return v*np.divide(2*np.arctan2(r,s),r,out=np.full_like(r,2.),where=r>0)[:,None]
    w,x,y,z=a.T;h,u,v,k=b.T
    t=np.stack([w*u-x*h-y*k+z*v,w*v-y*h-z*u+x*k,w*k-z*h-x*v+y*u],axis=1)
    norms=np.sqrt(np.einsum('ij,ij->i',t,t))
    assert np.max(norms)<.4 and np.min(np.einsum('ij,ij->i',a,b))>.9
    return t*np.divide(2*np.arcsin(norms),norms,out=np.full_like(norms,2.),where=norms>0)[:,None]
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    result={}
    for index,(n,k,folder,L) in enumerate(jobs):
        if index%4==0:resource(out)
        j=k*100
        with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as f:
            lines=itertools.islice(f,j-1,j+L)
            rows=[json.loads(s) for s in lines] if cold else list(map(json.loads,list(lines)))
        assert len(rows)==L+1 and all(r['step']==j+i and not r['contact'] for i,r in enumerate(rows))
        raw=np.array([r['qpos'][:13] for r in rows])
        with (ROOT/folder/'decisions.jsonl').open('rb') as f:
            frames=[json.loads(s)['frame'] for s in itertools.islice(f,k,k+L//100+1)]
        assert len(frames)==1+L//100
        assert all(r['step']==j+i*100 and r['qpos'][:13]==rows[i*100]['qpos'][:13] for i,r in enumerate(frames))
        vel=np.column_stack([np.diff(raw[:,:3],axis=0),spin(raw,cold)])/.002
        inner=[u for r in frames[1:] for u in r['inner']]
        sel=np.arange(96,L,100)[:,None]+np.arange(4)
        assert np.array_equal([u['step']-j-1 for u in inner],sel.ravel())
        err1=np.abs(vel[sel.ravel()][:,[0,1,5]]-np.array([u['velocity'] for u in inner])).max(0)
        err2=np.abs(vel[99::100]-np.array([u['qvel'][:6] for u in frames[1:]])).max(0)
        err=np.r_[err1,err2];assert err.max()<1e-9,(n,err)
        result[n]=(local(raw,None,cold)[0],err)
    return result
def axle(q,cold):
    h=yaw(q);_,l,p=chord(q[:,:2],h,cold)
    w,x,y,z=q[:,3:7].T
    if cold:
        vec=np.array([-.30,0.,-.12]);a=q[:,4:7]
        t=2*np.cross(a,vec);shift=vec+w[:,None]*t+np.cross(a,t)
        point=q[:,:2]+shift[:,:2]
        rear=(np.diff(point[:,0]+1j*point[:,1])*np.exp(-1j*h[:-1])).imag
    else:
        u=-.3*(1-2*(y*y+z*z))-.24*(x*z+w*y)
        v=-.6*(x*y+w*z)-.24*(y*z-w*x)
        rear=l+np.diff(v)*np.cos(h[:-1])-np.diff(u)*np.sin(h[:-1])
    return l,p,rear,spin(q,cold)[:,2]
def leader(t):
    for k in [3,4]:
        if t[k]*t[1]>0 and abs(t[k])>abs(t[7-k])+EPS:return k-2
    return 0

def fixture():
    checks=[]
    for axis,angle in [(0,.01),(0,-.01),(1,.008),(2,.002),(2,-.002),(2,0.)]:
        q=np.zeros((2,13));q[:,3]=1.;q[1,3]=math.cos(angle/2);q[1,4+axis]=math.sin(angle/2)
        q[1,:2]=[.001,.0002]
        known=.0002+(.12*math.sin(angle) if axis==0 else -.3*math.sin(angle) if axis==2 else 0.)
        for cold in (True,False):
            s=spin(q,cold)[0]
            l,p,r,b=axle(q,cold)
            assert max(abs(s-np.eye(3)[axis]*angle).max(),abs(r[0]-known),abs(l[0]-.0002),
                       abs(b[0]-(angle if axis==2 else 0.)))<1e-12
        checks.append([axis,angle,known])
    return checks
def source_lock():
    a=load(A/'SEAL.json');assert not a['labels_read']
    assert max(a['yaw_error']+a['series_error'])<=1e-9
    assert load(A/'CLOSEOUT.json')['completed'][rel(A/'SEAL.json')]==sha(A/'SEAL.json')
    assert a['wall_ns']<load(A/'INDEPENDENT_START.json')['wall_ns']
    files={rel(A/'SEAL.json'):sha(A/'SEAL.json'),**a['files']}
    for tag in ['FORECAST','MAIN_FORECAST']:
        for folder,key in [(I,'TRACE'),(U,'LIMIT'),(A,'RAYS'),(A,'YAW')]:
            f=folder/(tag+'.json');x=load(f);assert not x['labels_read']
            z=folder/(tag+'_'+key+'.npy')
            assert x['arrays'][rel(z)]==files[rel(z)]
            files[rel(f)]=sha(f)
    verify(files)
    return dict(files=files,source_seal=sha(A/'SEAL.json'),new_prediction=False,failed_candidate_used=False,labels_read=False)
def resolution(v):
    # Sum of baseline, lateral, omitted projected axle, attitude and sine remainder.
    x=v[0]-v[2]
    for k,y in enumerate(v[10:15],1):
        if y*x>0 and abs(y)>sum(abs(z) for j,z in enumerate(v[10:15],1) if j!=k)+EPS:return k
    return 0
def decompose(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    def read(home,name):return np.load(home/(name+'.npy'),mmap_mode='r',allow_pickle=False)
    src=load(out/'REGISTRATION.json')['source']
    prev0=load(A/(role+'.json'));prevsum=prev0['summary']
    pred=read(A,tag+'_YAW');prior=read(A,role+'_YAW_PARTS')
    trace=read(I,tag+'_TRACE');iref=load(I/(tag+'.json'))['records']
    ref=load(A/(tag+'.json'))['data']['arms'];assert len(ref)==610
    raw=read(Z,role+'_LABEL');ix=raw[:,0].astype(int);truth=raw[:,1:200]
    basepred=read(U,tag+'_LIMIT')[ix];candidate=read(A,tag+'_RAYS')[ix]
    archive=load(M96/(role+'.json'))['data']['arms']
    spans={n:np.arange(r['offset'],r['offset']+r['frames'],dtype=int) for n,r in archive.items()}
    assert set(spans)==set(ref) and len(ix)==4975 and len(set(ix))==4975
    focus={k:(u['name'],u['label']) for k,u in prevsum['cases'].items()}
    flags=read(A,role+'_PARTS')
    correct=flags[:,0]==flags[:,7];after=flags[:,0]==flags[:,12]
    assert ((~correct)&after).sum()==3 and (correct&(~after)).sum()==5
    changes={}
    for i,b in np.argwhere(correct!=after):
        n,=[n for n,span in spans.items() if i in span]
        key='change_'+str(i)+'_'+str(b);focus[key]=(n,int(i))
        changes[key]=dict(fixed=bool(after[i,b]),beam=int(b),actual=int(flags[i,0,b]),before=int(flags[i,7,b]),after=int(flags[i,12,b]))
    for key,v in prevsum['changed'].items():focus[key]=(v['name'],v['label'])
    ns=sorted((n for n in spans if len(spans[n])),key=lambda n:spans[n][0])
    jobs=[(n,*src['tasks'][n],100*len(spans[n])) for n in ns]
    logs={n:v for block in parallel(out,role,cold,jobs,True) for n,v in block.items()}
    assert set(logs)==set(ns)
    errs=np.max([v[1] for v in logs.values()],axis=0)
    def one(n):
        i=spans[n];L=100*len(i);o,m=ref[n];j=iref[n]['start']
        assert np.array_equal(ix[i],o+np.arange(len(i))) and iref[n]['length']==(m+1)*100
        target=logs[n][0];old=trace[j:j+L+1,:13]
        assert np.max(abs(target[100::100,:2]-truth[i,:2]))<1e-9
        assert np.max(abs(arc(yaw(target[100::100])-truth[i,2],cold)))<1e-9
        lt,pt,rt,wt=axle(target,cold);lo,po,ro,wo=axle(old,cold)
        base,b,_,y,dl,dr,dq,delta=pred[o*100:o*100+L].T
        assert max(abs(lo-y).max(),abs(po-b).max())<1e-9
        prev=prior[i[0]*100:i[0]*100+L]
        dr3=(rt-ro)/.30
        delta_l=(lt-lo)/.30;dp=np.sin(pt)-np.sin(po);dspin=wt-wo
        rp=delta_l-dp
        tilt=((lt-.3*np.sin(pt)-rt)-(lo-.3*np.sin(po)-ro))/.30
        assert np.max(abs(rp-prev[:,11]))<1e-9 and np.max(abs(pt-base-prev[:,0]))<1e-9
        assert np.max(abs(delta-prev[:,2]))<1e-9 and abs(np.sin(po+delta)-np.sin(po)-dl/.3).max()<1e-9
        if cold:
            # Difference of the two finite sine remainders.
            rem=(pt-np.sin(pt))-(po+delta-np.sin(po+delta))
            lat=((lt-lo)-dl)/.30
        else:
            dx=pt-(po+delta)
            rem=dx-2*np.cos((pt+po+delta)*.5)*np.sin(dx*.5)
            lat=delta_l-dl/.30
        d=np.column_stack([pt-base,rp,delta,dr3,tilt,delta_l,-dspin,dspin-dp,dr/.3,dq,po-base,lat,-dr3,-tilt,rem])
        assert d.shape==(L,15) and np.max(abs(d[:,1]-d[:,3:5].sum(1)))<1e-9
        assert np.max(abs(d[:,1]-d[:,5:8].sum(1)))<1e-9
        assert np.max(abs(d[:,0]-d[:,2]-d[:,10:].sum(1)))<1e-9
        return d
    rows=poolmap(ns,one,out)
    assert np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    data=np.vstack(rows);assert data.shape==(497500,15)
    resource(out)
    if cold:
        beats=np.array([[math.fsum(u) for u in a.T] for a in data.reshape(-1,100,15)])
        halves=np.array([[math.fsum(u) for u in a.T] for a in data.reshape(-1,50,15)]).reshape(-1,2,15)
        cum=np.vstack([beats[spans[n]].cumsum(0) for n in ns])
    else:
        import torch as th
        q=th.as_tensor(data,device='cuda',dtype=th.float64)
        half=q.reshape(-1,2,50,15).sum(2);bt=half.sum(1)
        lengths=[len(spans[n]) for n in ns]
        total=th.cat([t.cumsum(0) for t in bt.split(lengths)])
        assert (total[:,0]-total[:,2]-total[:,10:].sum(1)).abs().amax().item()<1e-9
        halves=half.cpu().numpy();beats=bt.cpu().numpy();cum=total.cpu().numpy()
    assert abs(arc(truth[:,2]-basepred[:,2],cold)-cum[:,0]).max()<1e-9
    assert abs(arc(truth[:,2]-candidate[:,2],cold)-(cum[:,0]-cum[:,2])).max()<1e-9
    def describe(ids):
        c=cum[ids]
        return dict(n=len(c),leads=np.bincount([leader(y) for y in c],minlength=3).tolist(),
          cause=np.bincount([resolution(y) for y in c],minlength=6).tolist(),
          abs_mean=(np.abs(c).mean(0).tolist() if len(c) else [None]*15))
    cases={}
    for key,(n,i) in focus.items():
        ids=spans[n];assert i in ids
        ii=ids[ids<=i];seg=beats[ii];t=cum[i]
        cases[key]=dict(label=int(i),name=n,beat=len(ii)+1,leader=leader(t),totals=t.tolist(),
           error=float(t[0]-t[2]),residual_lead=resolution(t),segments=seg.tolist(),
           halves=halves[ii].tolist(),cumulative=cum[ii].tolist())
    b4=cases['B'];assert b4['label']==2219 and b4['beat']==7 and cases['A']['label']==3240
    dom=[leader(b4['segments'][j-2]) for j in (4,5)]
    groups=load(V/(role+'.json'))['data']['groups'];watch={}
    for key in prevsum['watched']:
        f,g=key.split('/',1);names=groups[f][g]['names']
        watch[key]=describe(np.concatenate([spans[n] for n in names]))
    assert len(watch)==32
    agg=dict(all=describe(np.arange(4975)),cases=cases,changes=changes,watch=watch,
       B4_leads=dom,B4_rear3_both=dom==[1,1],B4_unmodelled_rear=b4['residual_lead']==3,
       errors=[float(abs(data[:,1]-data[:,3:5].sum(1)).max()),float(abs(data[:,1]-data[:,5:8].sum(1)).max()),
               float(abs(data[:,0]-data[:,2]-data[:,10:].sum(1)).max())],
       decoded=len(logs),anchors=[4975*4,4975],anchor_error=errs.tolist(),inherited=prevsum['inherited'],
       Q_tilt_available=False,actor_authorized=False,score_projection_gain=False,
       columns='pT-pI dR/d A00 dR3/d -dH/d dl/d -db db-dsin dRQ/d dpQ pO-pI lateral_error -dR3/d dH/d finite_sine')
    files=save(out,role+'_GEOMETRY',data)
    files.update(save(out,role+'_CUMULATIVE',cum))
    return dict(summary=agg,arrays=files)

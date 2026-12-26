"""T1301. Pose differencing and independent velocity anchors, scoring only."""
from t1301_motion import *
from t1243_geometry import local
import gzip,itertools,multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
EPS=1e-10
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        from t1301_split import decode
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
def breakdown(out,role,spans,ref,ix,truth,basepred,candidate,focus):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    def read(home,name):return np.load(home/(name+'.npy'),mmap_mode='r')
    src=load(out/'REGISTRATION.json')['source']
    predicted=read(out,tag+'_YAW');prior=read(A,role+'_YAW_PARTS')
    trace=read(I,tag+'_TRACE');iref=load(I/(tag+'.json'))['records']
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
        base,b,y,dl,dr,dq,g,delta=predicted[o*100:o*100+L].T
        assert max(abs(lo-y).max(),abs(po-b).max())<1e-9
        prev=prior[i[0]*100:i[0]*100+L]
        dr3=(rt-ro)/.30
        delta_l=(lt-lo)/.30;dp=np.sin(pt)-np.sin(po);dspin=wt-wo
        rp=delta_l-dp
        tilt=((lt-.3*np.sin(pt)-rt)-(lo-.3*np.sin(po)-ro))/.30
        assert np.max(abs(rp-prev[:,11]))<1e-9 and np.max(abs(pt-base-prev[:,0]))<1e-9
        d=np.column_stack([pt-base,rp,delta,dr3,tilt,delta_l,-dspin,dspin-dp,dr/.3,g*dr/.3,dq,g/100,prev[:,2]])
        assert d.shape==(L,13) and np.max(abs(d[:,1]-d[:,3:5].sum(1)))<1e-9
        assert np.max(abs(d[:,1]-d[:,5:8].sum(1)))<1e-9
        if cold:beats=np.array([[math.fsum(u) for u in a.T] for a in d.reshape(-1,100,13)])
        else:beats=d.reshape(-1,100,13).sum(1)
        cum=beats.cumsum(0)
        assert abs(arc(truth[i,2]-basepred[i,2],cold)-cum[:,0]).max()<1e-9
        assert abs(arc(truth[i,2]-candidate[i,2],cold)-(cum[:,0]-cum[:,2])).max()<1e-9
        return d,beats,cum
    ns=sorted((n for n in spans if len(spans[n])),key=lambda n:spans[n][0])
    rows=poolmap(ns,one,out)
    assert np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    data,beats,cum=[np.vstack(x) for x in zip(*rows)]
    assert data.shape==(497500,13)
    def describe(ids):
        t=cum[ids];e=t[:,0];h=e-t[:,2]
        ok=(e*t[:,2]>0)&(abs(h)<=abs(e)/2)
        lead=np.bincount([leader(y) for y in t],minlength=3)
        return dict(n=len(e),mae=[float(abs(v).mean()) for v in (e,h)],half=int(ok.sum()),
                    gain=int((abs(h)+EPS<abs(e)).sum()),loss=int((abs(e)+EPS<abs(h)).sum()),leaders=lead.tolist())
    cases={}
    for key,(n,i) in focus.items():
        ids=spans[n];assert i in ids
        ii=ids[ids<=i];seg=beats[ii];t=cum[i];e=float(t[0]);h=e-float(t[2])
        first=np.flatnonzero(abs(cum[ii,0])>EPS)
        cases[key]=dict(label=int(i),name=n,beat=len(ii)+1,leader=leader(t),totals=t.tolist(),
          first_error=int(first[0])+2 if len(first) else None,peak=int(np.argmax(abs(seg[:,0])))+2,
          same_half=bool(e*t[2]>0 and abs(h)<=abs(e)/2),after=h,segments=seg.tolist(),
          halves=data.reshape(-1,2,50,13)[ii].sum(2).tolist(),cumulative=cum[ii].tolist())
    special=cases['B'];assert special['beat']==7 and special['label']==2219 and cases['A']['label']==3240
    test=[]
    for beat in (4,5):
        v=special['segments'][beat-2];test.append(leader(v))
    return dict(all=describe(np.arange(4975)),cases=cases,closure=float(abs(data[:,1]-data[:,3:5].sum(1)).max()),
        reconstruction=float(abs(data[:,1]-data[:,5:8].sum(1)).max()),B4_leads=test,
        decoded=len(logs),anchors=[4975*4,4975],anchor_error=errs.tolist(),
        columns='T-I dR/.3 estimate dR3/.3 minus_tilt/.3 dl/.3 minus_spin spin_minus_dsin dr_Q/.3 predicted_dr/.3 dp_Q gain_div100 A00',
        labels_clock='100 steps per T1288 label, first segment ends at observation beat 2',
        Q_tilt_available=False),save(out,role+'_YAW_PARTS',data)

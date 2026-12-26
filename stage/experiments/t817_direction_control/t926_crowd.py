"""Only the frozen new actor is run, with the original five-body paired replay."""
import t917_learn as l
import t915_pair as p
import subprocess
import t922_memory as joint
from t917_learn import policy,pilot,base,core,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback,guard,end
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t926_crowd'
AUTH=base.DOC/'T926_CROWD_AUTHORIZATION.json'
PROTO=base.DOC/'T926_CROWD_PROTOCOL.md'
ROLES=['prepare','zero','verify','measure','audit','close']
panel=fixed.RUNS/'t925_panel'
pilot.OUT=OUT;pilot.AUTH=AUTH
p.guard=guard
def register():
    assert not OUT.exists() and not AUTH.exists()
    train=fixed.RUNS/'t924_joint'
    prev=fixed.RUNS/'t919_crowd'
    for folder in [panel,train,prev,p.OUT]:t.check_receipt(folder/'LOCAL_READBACK.json')
    a=read(train/'audit/RESULT.json')
    result=read(panel/'audit/RESULT.json')
    assert result['state']=='AUDIT_PASS' and result['eligible'] and a['eligible']
    auth=base.DOC/'T925_PANEL_AUTHORIZATION.json'
    assert read(auth)['theta']==a['theta']
    assert p.end('cold_archive')['state']=='AUDIT_PASS'
    pins=dict(read(auth)['inputs'])
    for f in [auth,HERE,PROTO,p.HERE,p.AUTH,p.OUT/'LOCAL_READBACK.json',panel/'LOCAL_READBACK.json',panel/'audit/RESULT.json',prev/'LOCAL_READBACK.json',prev/'audit/RESULT.json',Path(joint.__file__)]:
        pins[base.pin(f)]=fixed.sha(f)
    d=dict(inputs=pins,theta=a['theta'],roles=ROLES,maximum=4*p.CAP,cases=[0,1,2,3])
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir();print('registered',flush=True)

class Actor:
    def __init__(self,L,arm,model,c,cal):
        self.q=joint.make(L,cal['theta']);self.L=L;self.hidden=None
        base.set_stream(self.q,None)
        self.ctrl=None;self.sat=[0,0];self.spin=0
    def command(self,k,x,pose,centers):
        assert k==len(self.q.risk)
        with self.L.torch.no_grad():
            u,_,self.hidden,_=self.q.step(self.L.torch.from_numpy(x[None]),self.hidden)
        return u[0].numpy().copy()

def native(work,d,role,i=None):
    probe=role in ('zero','verify');proof=p.end('verify')
    des=p.end('motion');result={}
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(p,'Actor',Actor))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        for j in d['cases'] if probe else [i]:
            guard();key=str(j);card=des['cards'][key];h,centers=p.tracks(j)
            ep=work/key;ep.mkdir()
            write(ep/'ATTEMPT.json',dict(case=j,theta=d['theta'],cap=0 if probe else p.CAP))
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                s,v=p.sc.opened(des,key,N.worker,guard,ep)
            try:
                assert v==proof[str(2*j)]['reset']
                if not probe:assert v==end('verify')[key]['reset']
                row=p.episode(ep,s,'T924D',L,None,d,card,h,centers,probe,mj)
                if probe:
                    result[key]=dict(reset=v,**row)
                    assert result[key]==proof[str(2*j)]
                else:
                    write(ep/'DONE.json',row);return row
            finally:s.close()
        if role=='verify':assert result==end('zero')
        return result

def supervisor(work,d):
    assert end('zero')==end('verify')
    while not {8,9,10,11,14}<=leases.resource_sample()[0]:
        assert time.monotonic()-pilot.start<1200;time.sleep(.5)
    procs=[]
    with ExitStack() as stack:
        try:
            for j in d['cases']:
                f=stack.enter_context((work/f'role{j}.log').open('xb'))
                procs.append(subprocess.Popen(['taskset','-c',str(8+j),sys.executable,'-B',str(HERE),'worker','measure',str(j)],stdout=f,stderr=f))
            while any(q.poll() is None for q in procs):
                if time.monotonic()-pilot.start>1790 or any(q.poll() not in (None,0) for q in procs):
                    (OUT/'STOP').touch(exist_ok=True)
                time.sleep(.5)
        finally:codes=[q.wait() for q in procs]
    assert not any(codes),codes
    guard();return [end(f'measure/slot{j}') for j in d['cases']]

def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    raw=end('measure');prior=p.end('cold_archive')['rows']
    total=0;rows=[]
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for j,row in enumerate(raw):
            guard();key=str(j);ep=OUT/'measure'/f'slot{j}'/key
            assert end(f'measure/slot{j}')==row==read(ep/'DONE.json') and row['arm']=='T924D'
            assert read(ep/'ATTEMPT.json')==dict(case=j,theta=d['theta'],cap=p.CAP)
            for fn,h in row['hashes'].items():assert fixed.sha(ep/fn)==h
            with np.load(ep/'trace.npz') as f:z=dict(f)
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17);n=len(a);total+=n
            assert 0<n<=p.CAP and n==row['steps'] and n*.002==row['seconds'] and (ep/'steps.u8').read_bytes()==b'1'*n
            assert np.isfinite(a).all() and not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
            assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6]) and bool(a[-1,5])==(n==p.CAP)
            assert np.array_equal(np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20,a[:,4])
            assert bool(a[-1,3])==bool(row['contacts']) and set(row['contacts'])<=set(p.NAMES)
            assert np.array_equal(z['last'],a[-1,:3]) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
            assert len(z['actions'])==len(z['poses'])==len(z['states'])==row['decisions']==(n+99)//100
            v=proof[key]['reset']
            assert fixed.reset_values(z['states'][0],z['initial'],v['scene_sha256'],z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
            assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['actions'][0],proof[key]['action'])
            assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
            verdict=next(v for v,m in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,m])
            assert row['outcome']==verdict
            h,centers=p.tracks(j)
            assert np.array_equal(centers[1:n+1].reshape(n,10),a[:,7:])
            for k in range(0,n,10000):
                guard()
                ts=np.arange(k+1,min(n,k+10000)+1)*.002*.12/.1
                for m in range(10):
                    vals=np.interp(ts,np.arange(len(h)),h[:,m//2,m%2])
                    np.testing.assert_allclose(vals,a[k:k+10000,7+m],rtol=0,atol=1e-11)
            u,b=np.nonzero(z['ids']>=0);who=z['ids'][u,b];pos=z['poses'][u]
            ang=pos[:,2]+policy.ANG[b]
            rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
            np.testing.assert_allclose(np.linalg.norm(rays-centers[u*100,who],axis=1),h[0,who,4],atol=5e-6,rtol=0)
            assert len(set(who.tolist()))==row['seen']
            q=Actor(L,'T924D',None,None,d)
            for k,x in enumerate(z['states']):
                guard()
                assert np.array_equal(q.command(k,x,None,None),z['actions'][k])
            risk=np.array(q.q.risk)
            old=prior[str(j*2)];port=prior[str(j*2+1)]
            v=np.asarray(q.q.features)
            prior_ep=fixed.RUNS/f't919_crowd/measure/slot{j}/{j}'
            with (work/f'features{j}.npy').open('xb') as fh:np.save(fh,v)
            rows.append(dict(case=j,previous=read(prior_ep/'DONE.json')['outcome'],same917=fixed.sha(prior_ep/'physics.f64')==row['hashes']['physics.f64'],
                residual=int((v[:,0]>0).sum()),extrapolated=int(((v[:,0]>0)&(v[:,2]>0)).sum()),prior=old['outcome'],port=port['outcome'],new=verdict,time=row['seconds'],steps=n,
                seen=row['seen'],contacts=row['contacts'],active=int((risk>.5).sum()),max_risk=float(risk.max()),end_m=float(np.linalg.norm(z['last'][:2]-z['goal']))))
            with (work/f'risk{j}.npy').open('xb') as f:np.save(f,risk)
    assert total<=d['maximum'] and len(rows)==4
    return dict(state='AUDIT_PASS',physics=total,cold_steps=0,optimizer=0,missing=0,rows=rows,arrival=sum(v['new']=='arrival' for v in rows),retained=sum(v['prior']==v['new']=='arrival' for v in rows))

def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([HERE,AUTH,PROTO,*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='audit':return audit(work,d)
        return supervisor(work,d)
    result=l.record(work,execute)
    print(role,'PASS',result if role=='audit' else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

"""Read-only counterfactual feature inspection. No new rolls or actor fitting."""
import t922_memory as mem
import t917_learn as l
from t917_learn import pilot,base,core,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback,guard,end
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t922_shadow'
AUTH=base.DOC/'T922_MEMORY_AUTHORIZATION.json'
PROTO=base.DOC/'T922_MEMORY_PROTOCOL.md'
ROLES=['prepare','measure','audit','close']
pilot.OUT=OUT;pilot.AUTH=AUTH
sources=['t920_pair','t921_delay']
def register():
    assert not OUT.exists() and not AUTH.exists()
    pins=dict(read(l.AUTH)['inputs'])
    fs=[HERE,PROTO,Path(mem.__file__),l.HERE,Path(l.policy.__file__)]
    for name in sources:
        root=fixed.RUNS/name
        t.check_receipt(root/'LOCAL_READBACK.json')
        a=read(root/'audit/RESULT.json')
        assert a['state']=='AUDIT_PASS' and not a['eligible']
        fs.extend([root/'LOCAL_READBACK.json',root/'audit/RESULT.json',root/'measure/RESULT.json'])
    for f in fs:pins[base.pin(f)]=fixed.sha(f)
    d=dict(inputs=pins,roles=ROLES,cases=[[s,i] for s in sources for i in (0,2,4,6)],physical=0,updates=0)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir()
def synthetic(cold):
    z=np.zeros((2,2,2,3))
    z[:,:,0,2]=.15
    z[:,:,1,2]=[[.85,.25],[.50,.30]]
    z[:,:,1,1]=[[1.,0.],[0.,1.]]
    g,m=mem.paired_gradient(z,[1.,1.],.5)
    expected=np.array([1.+.25-1./24,1.+(.70+.10+.35+.15)/4-.05])
    v0=.5*expected[0]+.60*expected[1]
    v1=-.5*expected[0]+.20*expected[1]
    np.testing.assert_allclose(m,expected,atol=1e-13,rtol=0)
    np.testing.assert_allclose(g,[(v0+v1)/2,(v0-v1)/2],atol=1e-13,rtol=0)
    z[:,:,:,2]=0.
    alt,_=mem.paired_gradient(z,[1.,1.],.5)
    assert np.allclose(alt,[0.,expected[0]*.5])
    z[:]=0.;z[:,:,0,2]=1.
    a,b=mem.paired_gradient(z,[0.,0.],.5)
    assert not a.any() and not b.any()
    if cold:
        # Compute the two directional derivatives from separate scalar utilities.
        def utility(hit,extra):return -(hit*expected[0]/2+extra*expected[1])
        slope=[utility(0,.10)-utility(1,.70),utility(1,.15)-utility(0,.35)]
        np.testing.assert_allclose(np.linalg.solve([[1,1],[1,-1]],slope),g,atol=1e-13,rtol=0)
    return dict(gradient=g.tolist(),multipliers=m.tolist(),no_exposure=alt.tolist(),zero_control=a.tolist())
def score(work,d,cold):
    result={};total=0
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        q=mem.make(L,[0.,0.])
        for name,i in d['cases']:
            guard()
            root=fixed.RUNS/name;ep=root/'measure'/f'slot{i}/0'
            row=read(root/'measure/RESULT.json')[i]
            assert row==read(ep/'DONE.json') and row['arm']=='T917'
            for fn,h in row['hashes'].items():assert fixed.sha(ep/fn)==h
            with np.load(ep/'trace.npz') as f:z=dict(f)
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17);n=len(a);total+=n
            assert n==row['steps'] and len(z['states'])==row['decisions']
            base.set_stream(q,None);h=None
            fresh=mem.Rear(False);full=mem.Rear(True);v=[];u=[]
            with L.torch.no_grad():
                for k,x in enumerate(z['states']):
                    guard()
                    cmd,_,h,_=q.step(L.torch.from_numpy(x[None]),h)
                    assert np.array_equal(z['actions'][k],cmd[0].numpy())
                    v.append(full(x));u.append(fresh(x))
            v=np.array(v);u=np.array(u);f=np.array(q.features)
            assert np.array_equal(f[:,:2],v[:,:2]*np.array(q.risk)[:,None])
            assert np.array_equal(u[u[:,0]>0],v[u[:,0]>0])
            ts=np.arange(len(v))*100
            hits=(z['ids']==1).sum(1)
            person=a[ts,9:11];rel=person-z['poses'][:,:2]
            truth=((np.linalg.norm(rel,axis=1)<1.5)&(np.sum(rel*(a[np.minimum(ts+1,n-1),9:11]-person),axis=1)<0)&(hits==0)&(ts>=n-2500))
            cost=mem.exposure(a[:,:2],a[:,9:11])
            if cold:
                actual=[]
                for j,k in enumerate(ts):
                    gap=person[j]-z['poses'][j,:2]
                    vel=a[min(k+1,n-1),9:11]-person[j]
                    actual.append(1 not in z['ids'][j] and math.hypot(*gap)<1.5 and gap@vel<0 and (n-k)<=2500)
                assert np.array_equal(truth,actual)
                cnt=0;last=-1001
                for j in range(1,n):
                    if j%1000==0:guard()
                    if j>=500 and math.dist(a[j,:2],a[j-500,:2])<.025:last=j
                    if j-last<=1000 and math.dist(a[j,:2],a[j,9:11])<1.5 and (a[j,9:11]-a[j,:2])@(a[j,9:11]-a[j-1,9:11])<0:cnt+=1
                assert cnt/22000==cost
            key=row['key']
            data=np.column_stack([v,u,f,hits,truth,q.risk])
            if cold:assert np.array_equal(data,np.load(OUT/'measure'/f'{key}.npy'))
            else:
                with (work/f'{key}.npy').open('xb') as stream:np.save(stream,data)
            def last_hit(minimum):
                jj=np.flatnonzero(hits>=minimum)
                return float(jj[-1]/5) if len(jj) else None
            both=np.all(f[:,:2]!=0,axis=1)
            result[key]=dict(decisions=len(v),last3=last_hit(3),last1=last_hit(1),seconds=row['seconds'],exposure=cost,
                blind=int(truth.sum()),instant=int((truth&(u[:,0]>0)).sum()),memory=int((truth&(v[:,0]>0)).sum()),
                joint=int((truth&both).sum()),active=int((v[:,0]>0).sum()),joint_all=int(both.sum()),
                tail_active=int(((ts>=n-500)&(v[:,0]>0)).sum()),tail_joint=int(((ts>=n-500)&both).sum()))
    return dict(items=result,synthetic=synthetic(cold),prior_steps=total,physics=0,updates=0,missing=0)
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    if role!='measure':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([HERE,AUTH,PROTO,Path(mem.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        return
    def execute():
        result=score(OUT/role,d,role=='audit')
        if role=='audit':
            assert result==end('measure')
            result.update(state='AUDIT_PASS',eligible=False)
        return result
    print(role,l.record(OUT/role,execute)['synthetic'])
if __name__=='__main__':
    assert __debug__
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])

"""One DS-RNN four-case replay with T934 safety, original clock and vehicle."""
import t926_crowd as s
from t926_crowd import *
import t935_frozen as frozen
orig_entry=s.HERE
HERE=s.HERE=Path(__file__).resolve()
OUT=s.OUT=pilot.OUT=fixed.RUNS/'t936_crowd'
AUTH=s.AUTH=pilot.AUTH=base.DOC/'T936_CROWD_AUTHORIZATION.json'
PROTO=s.PROTO=base.DOC/'T936_CROWD_PROTOCOL.md'
s.joint=frozen
previous=fixed.RUNS/'t933_crowd'
panel=fixed.RUNS/'t935_panel'
def register():
    assert not OUT.exists() and not AUTH.exists()
    for folder in (panel,previous,frozen.train,p.OUT):t.check_receipt(folder/'LOCAL_READBACK.json')
    a=read(panel/'audit/RESULT.json');assert a['state']=='AUDIT_PASS'
    source=base.DOC/'T933_CROWD_AUTHORIZATION.json'
    learn=base.DOC/'T935_PANEL_AUTHORIZATION.json'
    d=read(source);leases.verify_inputs(d);leases.verify_inputs(read(learn))
    assert read(learn)['theta']==d['theta'] and p.CAP==204167 and d['maximum']==4*p.CAP
    d['inputs'].update(read(learn)['inputs'])
    for file in [HERE,PROTO,orig_entry,learn,source,panel/'LOCAL_READBACK.json',panel/'audit/RESULT.json',previous/'LOCAL_READBACK.json',previous/'audit/RESULT.json',Path(frozen.__file__)]:
        d['inputs'][base.pin(file)]=fixed.sha(file)
    d['upstream_pass']=bool(a['eligible'] and a['training_eligible'])
    d['actor']='T934_safety_final'
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered')
s.register=register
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
                row=p.episode(ep,s,'T934safety',L,None,d,card,h,centers,probe,mj)
                if probe:
                    result[key]=dict(reset=v,**row)
                    assert result[key]==proof[str(2*j)]
                else:
                    write(ep/'DONE.json',row);return row
            finally:s.close()
        if role=='verify':assert result==end('zero')
        return result


s.native=native
def old_audit(work,d):
    proof=end('verify');assert proof==end('zero')
    raw=end('measure');prior=p.end('cold_archive')['rows']
    total=0;rows=[]
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for j,row in enumerate(raw):
            guard();key=str(j);ep=OUT/'measure'/f'slot{j}'/key
            assert end(f'measure/slot{j}')==row==read(ep/'DONE.json') and row['arm']=='T934safety'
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
            q=Actor(L,'T934safety',None,None,d)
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


class Actor(s.Actor):
    def __init__(self,L,arm,model,c,cal):
        super().__init__(L,arm,model,c,cal)
        if records is not None:records.append(self.q)
records=None
s.Actor=Actor
def audit(work,d):
    global records
    records=[];result=old_audit(work,d)
    for row,q in zip(result['rows'],records,strict=True):
        j=row['case'];ep=previous/'measure'/f'slot{j}'/str(j);now=OUT/'measure'/f'slot{j}'/str(j)
        prior=read(ep/'DONE.json')
        diff=np.flatnonzero(np.any(np.array(q.extra)!=0,axis=1))
        row.update(old931=prior['outcome'],same931=fixed.sha(ep/'physics.f64')==fixed.sha(now/'physics.f64'),first=float(diff[0]*.2) if len(diff) else None,updates_pool=sum(v is not None and v!=u for u,v in zip(q.pool,q.pool[1:])),multi=sum(len(v)>1 for v in q.events),forecast_active=len(diff),actor=d['actor'])
    result['upstream_pass']=d['upstream_pass']
    result['retained_931']=sum(v['old931']==v['new']=='arrival' for v in result['rows'])
    return result
s.audit=audit
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),s.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s.run(sys.argv[1])

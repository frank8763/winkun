"""One T952 frozen pass in the four DS-RNN replays, using the original T936 interface."""
import t936_crowd as parent
import t952_policy as frozen
from t936_crowd import (s,p,l,base,guard,fixed,leases,fcntl,sys,time,pilot,t,read,write,end,Path,patch,ExitStack,policy,np)
import t935_team as smt
HERE=s.HERE=Path(__file__).resolve()
REF,SOURCE=parent.OUT,parent.AUTH
OUT=s.OUT=pilot.OUT=fixed.RUNS/'t954_crowd'
AUTH=s.AUTH=pilot.AUTH=base.DOC/'T954_CROWD_AUTHORIZATION.json'
PROTO=s.PROTO=base.DOC/'T954_CROWD_PROTOCOL.md'
s.joint=frozen
frozen.FIT=fixed.RUNS/'t952_trial/fit_recovered/RESULT.json'
previous=parent.previous
panel=fixed.RUNS/'t953_panel'

def register():
    assert not OUT.exists() and not AUTH.exists()
    for folder in (panel,REF,p.OUT,frozen.FIT.parents[1]):
        guard()
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for file in folder.rglob('START.json'):
            h=read(file)
            assert fixed.base.service.startticks(h['pid'])!=h['ticks']
    a=read(panel/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['missing']
    source=base.DOC/'T953_PANEL_AUTHORIZATION.json'
    d=read(SOURCE)
    leases.verify_inputs(d)
    prev=read(source)
    leases.verify_inputs(prev)
    assert d['cases']==[0,1,2,3] and prev['theta']==d['theta'] and p.CAP==204167 and d['maximum']==4*p.CAP
    assert a['gain']==prev['gain']==read(frozen.FIT)['gain']
    d['inputs'].update(prev['inputs'])
    for file in [HERE,PROTO,SOURCE,parent.HERE,source,panel/'LOCAL_READBACK.json',panel/'audit/RESULT.json',
                 REF/'LOCAL_READBACK.json',REF/'audit/RESULT.json',Path(frozen.__file__),frozen.FIT,Path(smt.__file__),Path(smt.team.__file__)]:
        d['inputs'][base.pin(file)]=fixed.sha(file)
    d.update(upstream_pass=bool(a['target'] and a['training_eligible']),actor='T952_paired',
             gain=a['gain'],cpus=smt.topology()[:4],max_bytes=256*2**20)
    leases.verify_inputs(d)
    guard()
    write(AUTH,d)
    OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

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
                row=p.episode(ep,s,'T952paired',L,None,d,card,h,centers,probe,mj)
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
            assert end(f'measure/slot{j}')==row==read(ep/'DONE.json') and row['arm']=='T952paired'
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
            q=Actor(L,'T952paired',None,None,d)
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
    for row,q in zip(result['rows'],records,strict=True):
        j=row['case']
        before=REF/'measure'/f'slot{j}'/str(j)
        after=OUT/'measure'/f'slot{j}'/str(j)
        with np.load(before/'trace.npz') as x,np.load(after/'trace.npz') as y:
            n=min(len(x['actions']),len(y['actions']))
            diff=np.flatnonzero((x['actions'][:n]!=y['actions'][:n]).any(axis=1))
            first=int(diff[0]) if len(diff) else None
            if first is not None:np.testing.assert_array_equal(x['states'][:first+1],y['states'][:first+1])
            hit={int(name.rsplit('_',1)[-1]) for name in row['contacts']}
            last=max((k for k,v in enumerate(y['ids']) if hit.intersection(v)),default=None)
            brake=int(np.sum(y['actions'][:,0]<=-.99))
            trailing=0
            for x0 in y['actions'][::-1,0]:
                if x0>-.99:break
                trailing+=1
        raw=np.fromfile(after/'physics.f64','<f8').reshape(-1,17)
        row.update(old936=read(before/'DONE.json')['outcome'],same936=fixed.sha(before/'physics.f64')==fixed.sha(after/'physics.f64'),
           first936=first,hit_last_echo_s=None if last is None else last*.2,
           brake_packets=brake,ending_brake_packets=trailing,continuations=sum(n>0 for n in q.track.added),
           pair_packets=sum(w>0 for w,s,b in q.commit),start_packets=sum(b for w,s,b in q.commit),
           stopped_hit=bool(row['contacts'] and np.linalg.norm(raw[-1,:2]-raw[-501,:2])<.025))
    result['retained936']=sum(v['new']==v['old936']=='arrival' for v in result['rows'])
    result['target']=result['retained936']==3 and result['arrival']==4
    result['promotion']=False
    return result
s.audit=audit
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),s.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if sys.argv[1]=='close':
                assert end('audit')['state']=='AUDIT_PASS'
                assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<256*2**20-2**20
            s.run(sys.argv[1])

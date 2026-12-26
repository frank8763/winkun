"""Same full-field confirmation harness with frozen T934 safety."""
import t935_team as smt
import t925_panel as s
from t925_panel import *
import t935_frozen as frozen
orig_entry=s.HERE
HERE=s.HERE=Path(__file__).resolve()
OUT=s.OUT=pilot.OUT=fixed.RUNS/'t935_panel'
AUTH=s.AUTH=pilot.AUTH=base.DOC/'T935_PANEL_AUTHORIZATION.json'
PROTO=s.PROTO=base.DOC/'T935_PANEL_PROTOCOL.md'
joint=s.joint=frozen
previous=fixed.RUNS/'t932_panel'
def register():
    assert not OUT.exists() and not AUTH.exists()
    train=frozen.train
    for folder in (train,previous):t.check_receipt(folder/'LOCAL_READBACK.json')
    a=read(train/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and read(previous/'audit/RESULT.json')['eligible']
    source=base.DOC/'T932_PANEL_AUTHORIZATION.json'
    learn=base.DOC/'T934_TRIAL_AUTHORIZATION.json'
    d=read(source);leases.verify_inputs(d);leases.verify_inputs(read(learn))
    assert d['theta']==read(learn)['theta']
    d['inputs'].update(read(learn)['inputs'])
    for file in [HERE,PROTO,Path(smt.__file__),orig_entry,source,learn,train/'LOCAL_READBACK.json',train/'audit/RESULT.json',train/'fit/RESULT.json',previous/'LOCAL_READBACK.json',previous/'audit/RESULT.json',Path(frozen.__file__)]:
        d['inputs'][base.pin(file)]=fixed.sha(file)
    d['training_eligible']=a['eligible']
    d['orig_slots']=d['slots']
    d['slots']=[slot[parity::2] for parity in [0,1] for slot in d['orig_slots']]
    assert len(d['slots'])==16 and all(len(v)==3 for v in d['slots'])
    d['actor']='T934_safety_final'
    assert d['roles']==ROLES and d['maximum']==2921200 and sum(map(len,d['slots']))==48
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered')
s.register=register
l.supervise=smt.supervise
def old_audit(work,d):
    proof=end('verify');assert proof==end('zero')
    raw=end('measure');orig=read(OLD)['table']
    total=0;rows={};stats={}
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        q=joint.make(L,d['theta'])
        for i,slot in enumerate(d['slots']):
            assert end(f'measure/slot{i}')==raw[i]
            for job in slot:
                guard();k=job['task'];env=job['environment'];label=k+'_'+env
                ep=OUT/'measure'/f'slot{i}'/label;rec=raw[i][label];old=orig[k][env]['new']
                assert rec==read(ep/'DONE.json') and read(ep/'ATTEMPT.json')==dict(job=job,theta=d['theta'],probe=False)
                for f,h in rec['hashes'].items():assert fixed.sha(ep/f)==h
                with np.load(ep/'trace.npz') as f:z=dict(f)
                a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9);n=len(a);total+=n
                assert rec['job']==job and n==rec['steps']==z['counts'].sum() and n<=job['limit'] and abs(rec['clock']-.002*n)<1e-8
                assert (ep/'steps.u8').read_bytes()==bytes([1])*n and np.isfinite(a).all()
                assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
                assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6])
                assert np.array_equal(np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20,a[:,4])
                assert bool(a[-1,5])==(n==job['limit']) and bool(a[-1,3])==bool(z['contacts'].size)
                assert rec['contacts']==z['contacts'].tolist() and np.array_equal(z['last_pose'],a[-1,:3])
                assert np.array_equal(z['poses'][1:],a[99:-1:100,:3]) and len(z['actions'])==(n+99)//100
                v=proof[label]['reset']
                assert fixed.reset_values(z['states'][0],z['initial'],str(z['scene']),z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
                assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['actions'][0],proof[label]['first'])
                assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
                hits=0
                if env=='dynamic':
                    m=d['motion'][k]
                    np.testing.assert_allclose(a[:,7:],base.window.positions(m,np.arange(1,n+1)),rtol=0,atol=1e-12)
                    j,beam=np.nonzero(z['hits']);p=z['poses'][j]
                    ang=p[:,2]+policy.ANG[beam]
                    ray=p[:,:2]+.48*np.c_[np.cos(p[:,2]),np.sin(p[:,2])]+6*z['states'][j,beam,None]*np.c_[np.cos(ang),np.sin(ang)]
                    centers=np.vstack([m['origin_xy'],a[:,7:]])[j*100]
                    np.testing.assert_allclose(np.linalg.norm(ray-centers,axis=1),m['radius_m'],atol=5e-6,rtol=0)
                    hits=int(z['hits'].any(axis=1).sum())
                else:assert not a[:,7:].any()
                verdict=next(v for v,j in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,j])
                assert rec['outcome']==verdict and rec['active']==np.count_nonzero(z['risk'])
                l.replay(q,L,z,guard)
                newfeat=np.asarray(q.features)
                prev=fixed.RUNS/'t918_reset/measure'/f'slot{i%8}'/label
                prevrec=read(prev/'DONE.json')
                assert prevrec['job']==job and fixed.sha(prev/'physics.f64')==prevrec['hashes']['physics.f64']
                assert prevrec['outcome']==old['outcome']
                path=fixed.ROOT/old['trace']
                with np.load(path) as f:same=np.array_equal(z['actions'],f['actions'])
                rows[label]=dict(task=k,prior_steps=prevrec['steps'],residual=int((newfeat[:,0]>0).sum()),
                    extrapolated=int(((newfeat[:,0]>0)&(newfeat[:,2]>0)).sum()),same917=rec['hashes']['physics.f64']==prevrec['hashes']['physics.f64'],environment=env,old=old['outcome'],new=verdict,steps=n,active=rec['active'],hits=hits,
                    contacts=rec['contacts'],commands_equal=same,physics_equal=fixed.sha(path.parent/'physics.f64')==rec['hashes']['physics.f64'])
    assert total<=d['maximum'] and len(rows)==48
    for env in ('static','dynamic'):
        part=[v for v in rows.values() if v['environment']==env]
        assert len(part)==24 and sum(v['old']=='arrival' for v in part)==23
        stats[env]=dict(retained=sum(v['old']==v['new']=='arrival' for v in part),short_medium=sum(v['new']=='arrival' and not v['task'].endswith('3') for v in part),
                       **{name:sum(v['new']==name for v in part) for name in ['arrival','collision','timeout','boundary']})
    eligible=all(s['retained']==23 and s['short_medium']==16 and not s['timeout']+s['boundary'] for s in stats.values())
    return dict(state='AUDIT_PASS',physics=total,cold_steps=0,optimizer=0,missing=0,stats=stats,rows=rows,eligible=eligible)


def audit(work,d):
    records=[];replay=l.replay
    def collect(q,L,z,guard):
        replay(q,L,z,guard)
        assert len(q.deltas)==len(z['actions'])
        records.append(dict(prediction_active=int(np.any(np.array(q.deltas)!=0,axis=1).sum()),new_active=int(np.any(np.array(q.extra)!=0,axis=1).sum())))
    with patch.object(l,'replay',collect):result=old_audit(work,d)
    baseline=read(previous/'audit/RESULT.json')['rows']
    for (label,row),obs in zip(result['rows'].items(),records,strict=True):
        prior=baseline[label]
        assert prior['new']==row['old']
        ep=next((previous/'measure').glob('slot*/'+label));now=next((OUT/'measure').glob('slot*/'+label))
        row.update(**obs,old931=prior['new'],steps931=prior['steps'],same931=fixed.sha(ep/'physics.f64')==fixed.sha(now/'physics.f64'))
    result['training_eligible']=d['training_eligible']
    return result
s.audit=audit
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),s.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s.run(sys.argv[1])

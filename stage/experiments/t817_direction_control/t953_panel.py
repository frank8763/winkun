"""T953. One paired panel. Restore exactly the T952 sealed policy."""
import t950_panel as parent
import t952_policy as policy
from t950_panel import s, prior, pilot, smt, base, fixed, l, t, read, write, guard, end, leases
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sys, fcntl
HERE=Path(__file__).resolve()
REF,SOURCE=parent.OUT,parent.AUTH
OUT=fixed.RUNS/'t953_panel'
AUTH=base.DOC/'T953_PANEL_AUTHORIZATION.json'
PROTO=base.DOC/'T953_PANEL_PROTOCOL.md'
TRIAL=fixed.RUNS/'t952_trial'
policy.FIT=TRIAL/'fit_recovered/RESULT.json'
RECOVERY=base.DOC/'T952_WRITE_RECOVERY_AUTHORIZATION.json'
POLICY=base.DOC/'T952_TRIAL_AUTHORIZATION.json'
for mod in (parent,prior,s,pilot):
    mod.OUT,mod.AUTH=OUT,AUTH
s.HERE,s.PROTO=HERE,PROTO
s.joint=prior.joint=policy

def register():
    assert not AUTH.exists() and not OUT.exists()
    d=read(SOURCE)
    train=read(POLICY)
    leases.verify_inputs(d)
    leases.verify_inputs(train)
    leases.verify_inputs(read(RECOVERY))
    assert read(TRIAL/'test/FIT_SEAL.json')['control']==fixed.sha(policy.FIT)
    assert d['theta']==train['theta'] and d['maximum']==2921200
    assert len(d['slots'])==16 and all(len(v)==3 for v in d['slots'])
    assert len({(j['task'],j['environment']) for v in d['slots'] for j in v})==48
    for folder in (TRIAL,REF):
        guard()
        t.check_receipt(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            r=read(f)
            assert fixed.base.service.startticks(r['pid'])!=r['ticks']
    a=read(TRIAL/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['missing']
    assert a['gain']==read(policy.FIT)['gain']
    assert train['inputs'][base.pin(Path(policy.__file__))]==fixed.sha(Path(policy.__file__))
    for f in [HERE,PROTO,SOURCE,POLICY,parent.HERE,Path(policy.__file__),policy.FIT,RECOVERY,
              TRIAL/'audit/RESULT.json',TRIAL/'LOCAL_READBACK.json',REF/'audit/RESULT.json',REF/'LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(actor='T952_paired',training_eligible=a['eligible'],gain=a['gain'],cpus=smt.topology(),
             tests=policy.synthetic(),actor_updates=0)
    guard()
    leases.verify_inputs(d)
    write(AUTH,d)
    OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

def audit(work,d):
    assert d['tests']==policy.synthetic() and d['gain']==read(policy.FIT)['gain']
    records=[]
    replay=l.replay
    def collect(q,L,z,check):
        replay(q,L,z,check)
        assert len(q.commit)==len(z['actions'])
        records.append(dict(pair_packets=sum(w>0 for w,s,b in q.commit),
                            start_packets=sum(b for w,s,b in q.commit)))
    with patch.object(l,'replay',collect):
        result=parent.audit(work,d)
    old=read(REF/'audit/RESULT.json')['rows']
    for (label,row),trace in zip(result['rows'].items(),records,strict=True):
        guard()
        before,=list((REF/'measure').glob('slot*/'+label))
        after,=list((OUT/'measure').glob('slot*/'+label))
        with np.load(before/'trace.npz') as a,np.load(after/'trace.npz') as b:
            n=min(len(a['actions']),len(b['actions']))
            diff=np.flatnonzero((a['actions'][:n]!=b['actions'][:n]).any(axis=1))
            first=int(diff[0]) if len(diff) else None
            if first is not None:np.testing.assert_array_equal(a['states'][:first+1],b['states'][:first+1])
            assert b['actions'][0].tolist()==end('verify')[label]['first']
        row.update(**trace,prior950=old[label]['new'],steps950=old[label]['steps'],first950=first,
                   same950=fixed.sha(before/'physics.f64')==fixed.sha(after/'physics.f64'))
    for env,stats in result['stats'].items():
        rows=[r for r in result['rows'].values() if r['environment']==env]
        stats.update(retained950=sum(r['new']==r['prior950']=='arrival' for r in rows),
            same950=sum(r['same950'] for r in rows),start_cases=sum(r['start_packets']>0 for r in rows),
            pair_cases=sum(r['pair_packets']>0 for r in rows),
            lost=[r['task'] for r in rows if r['prior950']=='arrival' and r['new']!='arrival'],
            gained=[r['task'] for r in rows if r['prior950']!='arrival' and r['new']=='arrival'])
    result.update(actor=d['actor'],target=all(u['arrival']==24 for u in result['stats'].values()),
                  gain=d['gain'],promotion=False)
    result['eligible']=bool(result['eligible'] and all(u['retained950']==23 for u in result['stats'].values()))
    return result

s.register=register
s.audit=audit
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),s.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if sys.argv[1]=='close':
                assert end('audit')['state']=='AUDIT_PASS'
                assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<512*2**20-2**20
            s.run(sys.argv[1])

"""One new T502 panel using the T934 actor with causal sparse-track continuation."""
from pathlib import Path
import sys
import fcntl
from unittest.mock import patch
import numpy as np

import t935_panel as prior
import t950_tracking as tracker
from t935_panel import s, smt, pilot, base, fixed, l, t, read, write, guard, end, leases

HERE = Path(__file__).resolve()
REF, SOURCE = prior.OUT, prior.AUTH
OUT = fixed.RUNS/'t950_panel'
AUTH = base.DOC/'T950_PANEL_AUTHORIZATION.json'
PROTO = base.DOC/'T950_PANEL_PROTOCOL.md'
for mod in (prior,s,pilot):
    mod.OUT, mod.AUTH = OUT, AUTH
s.HERE, s.PROTO = HERE, PROTO
prior.joint = s.joint = tracker


def register():
    assert not OUT.exists() and not AUTH.exists()
    d=read(SOURCE)
    leases.verify_inputs(d)
    last=fixed.RUNS/'t949_transfer'
    inputs=[HERE,PROTO,Path(tracker.__file__),Path(tracker.old.__file__),
            Path(prior.__file__),SOURCE,Path(smt.team.__file__),Path(smt.__file__),
            REF/'audit/RESULT.json',last/'audit/RESULT.json']
    for root in (REF,last,fixed.RUNS/'t949_report'):
        t.check_receipt(root/'LOCAL_READBACK.json')
        inputs.append(root/'LOCAL_READBACK.json')
        for f in root.rglob('START.json'):
            u=read(f)
            assert fixed.base.service.startticks(u['pid'])!=u['ticks']
    for f in inputs:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    assert read(REF/'audit/RESULT.json')['eligible']
    assert read(last/'audit/RESULT.json')['state']=='AUDIT_PASS'
    jobs=sum(d['slots'],[])
    assert len(d['slots'])==16 and all(len(g)==3 for g in d['slots'])
    assert len({(j['task'],j['environment']) for j in jobs})==48
    assert sum(j['limit'] for j in jobs)==d['maximum']==2921200
    d.update(actor='T950_sparse_T934',synthetic=tracker.synthetic(),cpus=smt.topology(),
             training_eligible=False,actor_updates=0,max_bytes=512*2**20)
    guard()
    leases.verify_inputs(d)
    write(AUTH,d)
    OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)


def audit(work,d):
    assert tracker.synthetic()==d['synthetic']
    check=read(SOURCE)
    for k in ('theta','slots','motion','maximum'):
        assert d[k]==check[k]
    original=l.replay
    observations=[]
    def watch(q,L,z,guard):
        original(q,L,z,guard)
        n=np.asarray(q.track.added)
        assert len(n)==len(z['actions'])
        observations.append(dict(continuations=int((n>0).sum()),pooled=int(((n>0)&(z['risk']>=.10)).sum())))
    with patch.object(l,'replay',watch):
        result=prior.audit(work,d)
    baseline=read(REF/'audit/RESULT.json')['rows']
    for (label,row),counts in zip(result['rows'].items(),observations,strict=True):
        before=next((REF/'measure').glob('slot*/'+label))
        after=next((OUT/'measure').glob('slot*/'+label))
        for folder in (before,after):
            rec=read(folder/'DONE.json')
            for fn,h in rec['hashes'].items():
                assert fixed.sha(folder/fn)==h
        with np.load(before/'trace.npz') as a,np.load(after/'trace.npz') as b:
            n=min(len(a['actions']),len(b['actions']))
            diff=np.flatnonzero((a['actions'][:n]!=b['actions'][:n]).any(axis=1))
            first=int(diff[0]) if len(diff) else None
            if first is not None:
                assert np.array_equal(a['states'][:first+1],b['states'][:first+1])
        br=baseline[label]
        assert br['new']==row['old']
        row.update(**counts,prior934=br['new'],steps934=br['steps'],first_action_change=first,
                   same934=fixed.sha(before/'physics.f64')==fixed.sha(after/'physics.f64'))
    for env in ('static','dynamic'):
        part=[v for v in result['rows'].values() if v['environment']==env]
        result['stats'][env].update(same934=sum(v['same934'] for v in part),
            changes=sum(v['first_action_change'] is not None for v in part),
            added_packets=sum(v['continuations'] for v in part),pooled_packets=sum(v['pooled'] for v in part),
            hit_episodes=sum(v['hits']>0 for v in part),hits=sum(v['hits'] for v in part),
            steps=sum(v['steps'] for v in part),prior_steps934=sum(v['steps934'] for v in part))
    assert len(observations)==48 and result['physics']<=d['maximum']
    result.update(actor='T950_sparse_T934',promotion=False)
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

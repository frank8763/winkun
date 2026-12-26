"""Same full-field confirmation harness with frozen T928 NN."""
import t925_panel as s
from t925_panel import *
import t929_frozen as frozen
orig_entry=s.HERE
HERE=s.HERE=Path(__file__).resolve()
OUT=s.OUT=pilot.OUT=fixed.RUNS/'t929_panel'
AUTH=s.AUTH=pilot.AUTH=base.DOC/'T929_PANEL_AUTHORIZATION.json'
PROTO=s.PROTO=base.DOC/'T929_PANEL_PROTOCOL.md'
s.joint=frozen
previous=fixed.RUNS/'t925_panel'
def register():
    assert not OUT.exists() and not AUTH.exists()
    train=frozen.train
    for folder in (train,fixed.RUNS/'t928_review',previous):t.check_receipt(folder/'LOCAL_READBACK.json')
    a=read(train/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['eligible'] and read(previous/'audit/RESULT.json')['eligible']
    source=base.DOC/'T925_PANEL_AUTHORIZATION.json'
    learn=base.DOC/'T928_TRIAL_AUTHORIZATION.json'
    d=read(source);leases.verify_inputs(d);leases.verify_inputs(read(learn))
    assert d['theta']==read(learn)['theta']
    d['inputs'].update(read(learn)['inputs'])
    for file in [HERE,PROTO,orig_entry,source,learn,train/'LOCAL_READBACK.json',train/'audit/RESULT.json',train/'learn2/RESULT.json',train/'fit/RESULT.json',previous/'LOCAL_READBACK.json',previous/'audit/RESULT.json',Path(frozen.__file__)]:
        d['inputs'][base.pin(file)]=fixed.sha(file)
    d['actor']='T928_NN_final'
    assert d['roles']==ROLES and d['maximum']==2921200 and sum(map(len,d['slots']))==48
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered')
s.register=register
old_audit=s.audit
def audit(work,d):
    records=[];replay=l.replay
    def collect(q,L,z,guard):
        replay(q,L,z,guard)
        assert len(q.deltas)==len(z['actions'])
        records.append(dict(prediction_active=int(np.any(np.array(q.deltas)!=0,axis=1).sum()),shift=q.shift.tolist()))
    with patch.object(l,'replay',collect):result=old_audit(work,d)
    baseline=read(previous/'audit/RESULT.json')['rows']
    for (label,row),obs in zip(result['rows'].items(),records,strict=True):
        prior=baseline[label]
        assert prior['new']==row['old']
        ep=next((previous/'measure').glob('slot*/'+label));now=next((OUT/'measure').glob('slot*/'+label))
        row.update(**obs,oldD=prior['new'],stepsD=prior['steps'],sameD=fixed.sha(ep/'physics.f64')==fixed.sha(now/'physics.f64'))
    return result
s.audit=audit
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),s.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s.run(sys.argv[1])

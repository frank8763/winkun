"""Finish the bounded cold review in separate single-bind processes, without stepping."""
import sys,os,subprocess,fcntl,traceback
from pathlib import Path
import t963_risk as s
from t963_risk import read,write,base,fixed,leases,guard,end,OUT,AUTH
HERE=Path(__file__).resolve()
DOC=base.DOC/'T963_AUDIT_RECOVERY.md'
REC=OUT/'audit_recovered'
PIN=REC/'INPUTS.json'
def files():
    return sorted(f for f in OUT.rglob('*') if f.is_file())
def verify():
    s.cal.resource();s.smt.topology();guard()
    d=read(AUTH);leases.verify_inputs(d)
    assert fixed.sha(AUTH)=='bb05547cf29e9de46673bfa4a81457c848439674e17f8a430207dcedc0d1c4df'
    assert d['cards']==s.cards() and d['actions']==s.ACTIONS
    assert end('zero')==end('verify') and read(OUT/'test/FIT_SEAL.json')=={'sha':fixed.sha(OUT/'fit/RESULT.json')}
    assert end('fit')['train_sha']==fixed.sha(OUT/'train/RESULT.json')
    for p in OUT.rglob('START.json'):
        j=read(p);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert fixed.base.service.startticks(854763)!='35288820'
    fail=read(OUT/'audit/FAILED.json')
    assert 'worker must be pinned and single-threaded' in fail['error'] and fail['recorded_steps']==0
    assert not (OUT/'audit/RESULT.json').exists() and not (OUT/'audit/test/worker6').exists()
    assert not (OUT/'LOCAL_READBACK.json').exists()
    return d
def child(role):
    d=verify();p=read(PIN);leases.verify_inputs(p)
    assert os.getppid()==p['pid'] and fixed.base.service.startticks(os.getppid())==p['ticks']
    dest=REC/role
    def check():
        f=end('fit');v=end('score')
        if role in ('train','test'):
            for i,cpu in enumerate(s.smt.CPUS):
                assert read(OUT/role/f'slot{i}/START.json')['cpu']==cpu
            data,n=s.collect(dest,d,role,True)
            assert data==(f if role=='train' else v)[role]
            return dict(geometry_rechecked=n,physics=data['physics'],decisions=data['decisions'],n=len(data['rows']),counts=s.net.counts(data['rows']))
        assert role=='compare'
        tr=end('audit_recovered/train');te=end('audit_recovered/test')
        steps=tr['physics']+te['physics']
        assert tr['n']==64 and te['n']==32 and steps<=d['maximum']
        cold=s.net.fit(f['train']['rows'],guard);assert cold==f['model']
        check=s.net.score(v['test']['rows'],cold)
        assert check==v['analysis']
        s.net.independent(v['test']['rows'],cold,check)
        return dict(state='AUDIT_PASS',original_audit='FAILED',resumed=True,new_physics=0,
            physics=steps,decisions=tr['decisions']+te['decisions'],geometry_rechecked=tr['geometry_rechecked']+te['geometry_rechecked'],
            train_physics=tr['physics'],test_physics=te['physics'],train=tr['counts'],test=te['counts'],summary=check['summary'],
            actor_updates=0,predictor_steps=s.net.STEPS,cold_discarded=s.net.STEPS,missing=0,score_sha=fixed.sha(OUT/'score/RESULT.json'))
    s.l.record(dest,check)
def main():
    d=verify();assert not REC.exists()
    prev=files();assert len(prev)==2760
    extra=[s.HERE,s.PROTO,s.CHAIN,AUTH,s.SOURCES,s.GAIN,Path(s.net.__file__),HERE,DOC]
    REC.mkdir()
    write(PIN,dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),max_seconds=1200,new_physics=0,
        new_rollouts=0,discard_steps=240,inputs={base.pin(f):fixed.sha(f) for f in [*prev,*extra]}))
    for role in ('train','test','compare'):
        guard();subprocess.run([sys.executable,'-B',str(HERE),role],check=True,timeout=300)
        end('audit_recovered/'+role);print(role,'verified',flush=True)
    a=end('audit_recovered/compare');assert a['state']=='AUDIT_PASS'
    write(REC/'RESULT.json',a)
    leases.verify_inputs(read(PIN));leases.verify_inputs(d)
    assert sum(f.stat().st_size for f in files() if REC in f.parents)<15*2**20
    assert sum(f.stat().st_size for f in files())<d['max_bytes']-2**20
    s.t.receipt([*extra,*files()],OUT/'LOCAL_READBACK.json')
    print('READBACK',len(read(OUT/'LOCAL_READBACK.json')['members']),a['physics'],a['summary']['gate'])
if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[1])
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not REC.exists()
            try:main()
            except BaseException:
                if REC.is_dir():write(REC/'FAILED.json',dict(error=traceback.format_exc()))
                raise

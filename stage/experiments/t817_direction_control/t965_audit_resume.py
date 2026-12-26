"""Finish the bounded cold review in separate single-bind processes, without stepping."""
import sys,os,subprocess,fcntl,traceback
from pathlib import Path
import t965_trial as s
from t965_trial import read,write,base,fixed,leases,guard,end,OUT,AUTH
HERE=Path(__file__).resolve()
DOC=base.DOC/'T965_AUDIT_RECOVERY.md'
REC=OUT/'audit_recovered'
PIN=REC/'INPUTS.json'
def files():
    return sorted(f for f in OUT.rglob('*') if f.is_file())
def verify():
    s.cal.resource();s.smt.topology();guard()
    d=read(AUTH);leases.verify_inputs(d)
    assert fixed.sha(AUTH)=='91542bd810fa539cc0fb8fe44d795b6169a339950e367a784b211ae25d839330'
    assert d['cards']==s.cards() and d['roles']==s.ROLES
    assert end('zero')==end('verify') and read(OUT/'test/FIT_SEAL.json')=={'sha':fixed.sha(OUT/'fit/RESULT.json')}
    assert end('fit')['train_sha']==fixed.sha(OUT/'train/RESULT.json')
    for p in OUT.rglob('START.json'):
        j=read(p);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    assert fixed.base.service.startticks(867766)!='35686148'
    fail=read(OUT/'train_audit/FAILED.json')
    assert 'Native workers cannot learn' in fail['error'] and fail['recorded_steps']==0
    assert not (OUT/'train_audit/RESULT.json').exists() and 'loss.backward()' in fail['error']
    assert end('score')['test_sha']==fixed.sha(OUT/'test/RESULT.json')
    assert not (OUT/'LOCAL_READBACK.json').exists()
    return d
def child(role):
    d=verify();p=read(PIN);leases.verify_inputs(p)
    assert os.getppid()==p['pid'] and fixed.base.service.startticks(os.getppid())==p['ticks']
    dest=REC/role
    def check():
        f=end('fit');v=end('score')
        if role in ('train','test','shadow'):
            phase='test' if role=='test' else 'train'
            labels,traces,n,T=s.collect(dest,d,phase,role!='shadow')
            assert labels==(v if role=='test' else f)['labels']
            if role=='shadow':
                assert end('audit_recovered/train')['counts']==s.counts(labels)
                models=s.net.train(T,traces,labels,guard,cold=True)
                assert models==f['models']
                return dict(discarded=sum(len(x['updates']) for x in models.values()),sha={k:x['sha'] for k,x in models.items()})
            if role=='test':assert s.paired(labels,True)==v['analysis']
            assert n>0
            return dict(geometry_rechecked=n,counts=s.counts(labels))
        assert role=='compare'
        tr=end('audit_recovered/train');te=end('audit_recovered/test');shadow=end('audit_recovered/shadow')
        steps=tr['counts']['steps']+te['counts']['steps']
        assert tr['counts']['n']==64 and te['counts']['n']==128 and steps<=d['maximum']
        updates={k:len(m['updates']) for k,m in f['models'].items()}
        assert shadow['discarded']==sum(updates.values())==18
        assert v['analysis']==s.paired(v['labels'],True)
        return dict(state='AUDIT_PASS',original_audit='FAILED',resumed=True,new_physics=0,
            physics=steps,decisions=tr['counts']['decisions']+te['counts']['decisions'],
            geometry_rechecked=tr['geometry_rechecked']+te['geometry_rechecked'],
            train=tr['counts'],test=te['counts'],analysis=v['analysis'],actor_updates=updates,states=shadow['sha'],
            distinct_trained=len(set(shadow['sha'].values())),cold_discarded=shadow['discarded'],missing=0,
            score_sha=fixed.sha(OUT/'score/RESULT.json'))
    s.l.record(dest,check)
def main():
    d=verify();assert not REC.exists()
    prev=files();assert len(prev)==1510
    extra=[s.HERE,s.PROTO,s.CHAIN,AUTH,s.SOURCES,Path(s.net.__file__),HERE,DOC]
    REC.mkdir()
    write(PIN,dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),max_seconds=1200,new_physics=0,
        new_rollouts=0,discard_steps=18,inputs={base.pin(f):fixed.sha(f) for f in [*prev,*extra]}))
    for role in ('train','test','shadow','compare'):
        guard();subprocess.run([sys.executable,'-B',str(HERE),role],check=True,timeout=300)
        end('audit_recovered/'+role);print(role,'verified',flush=True)
    a=end('audit_recovered/compare');assert a['state']=='AUDIT_PASS'
    write(REC/'RESULT.json',a)
    leases.verify_inputs(read(PIN));leases.verify_inputs(d)
    assert sum(f.stat().st_size for f in files() if REC in f.parents)<15*2**20
    assert sum(f.stat().st_size for f in files())<d['bytes_max']-2**20
    s.t.receipt([*extra,*files()],OUT/'LOCAL_READBACK.json')
    print('READBACK',len(read(OUT/'LOCAL_READBACK.json')['members']),a['physics'],a['analysis']['gate'])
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


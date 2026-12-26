"""An exit-checked, zero-fit follow-up to T998. A failure never authorizes a policy."""
import os,sys,fcntl,traceback
from pathlib import Path
import t998_trial as q
from t998_trial import D,E,R,s,t,base,read,write,fixed,guard,src
import t999_head as trace

OUT=R/'t999_head'
AUTH=D/'T999_HEAD_AUTHORIZATION.json'
PROTO=D/'T999_HEAD_PROTOCOL.md'
FILES=[Path(__file__).resolve(),Path(trace.__file__),E/'t996_trace.py',E/'t999_chain.sh',PROTO]
def retired(folder,auth):
    spec=read(auth)
    assert fixed.base.service.startticks(spec['service_pid'])!=spec['service_ticks']
    assert not list(folder.rglob('FAIL*')) and not (folder/'STOP').exists()
    for path in folder.rglob('START.json'):
        proc=read(path)
        assert proc['auth']==fixed.sha(auth) and fixed.base.service.startticks(proc['pid'])!=proc['ticks']
        assert read(path.parent/'END.json')['state']=='PASS'
    t.check_receipt(folder/'LOCAL_READBACK.json')

def register():
    assert not AUTH.exists() and not OUT.exists()
    assert fixed.sha(q.AUTH)==os.environ['T998_SHA'] and fixed.sha(src.AUTH)==src.EXPECTED
    retired(q.OUT,q.AUTH)
    joint=R/'t997_evidence/LOCAL_READBACK.json'
    assert fixed.sha(joint)=='5c29819b5dcdc41e3e21e713e975c2e2efa9655f628852e2a0e5b821e383932b'
    t.check_receipt(joint)
    a=read(q.OUT/'audit/RESULT.json')
    assert not a['passed'] and not all(a['gate'].values()) and a['state']=='AUDIT_PASS'
    assert a['missing']==a['actor_updates']==0 and fixed.sha(q.OUT/'estimate/RESULT.json')==a['sha']
    inputs=read(q.AUTH)['inputs'].copy()
    for v in read(q.OUT/'LOCAL_READBACK.json')['members']:
        inputs[v['path']]=v['sha256']
    for f in [*FILES,q.AUTH,q.OUT/'LOCAL_READBACK.json',joint,D/'NEXT_AFTER_T997.md']:
        inputs[base.pin(f)]=fixed.sha(f)
    s.leases.verify_inputs(dict(inputs=inputs))
    used=sum(f.stat().st_size for root in (src.OUT,src.REPORT,q.OUT,R/'t997_evidence') for f in root.rglob('*') if f.is_file())
    assert used+12*2**20<2**30
    pid=int(os.environ['STAGE_SERVICE_PID'])
    assert s.workers.topology()==s.smt.topology() and s.workers._resources()[0]==s.workers.CORES
    d=dict(inputs=inputs,source=fixed.sha(q.AUTH),service_pid=pid,service_ticks=fixed.base.service.startticks(pid),
           source_bytes=used,bytes_max=12*2**20,resource=s.cal.resource(),sequences_per_path=384,
           observations_per_path=768,physical=0,actor_updates=0,optimizer_steps=0,allow_promotion=False)
    write(AUTH,d);OUT.mkdir()
    print('T999 REGISTERED',fixed.sha(AUTH),len(inputs),flush=True)

def execute(role):
    assert not s.cal.resource()['overlap']
    if role=='prepare':return register()
    d=read(AUTH)
    s.leases.verify_inputs(d)
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    assert d['service_pid']==int(os.environ['STAGE_SERVICE_PID'])
    assert fixed.base.service.startticks(d['service_pid'])==d['service_ticks']
    s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
    if role=='close':
        a=s.end('audit')
        assert a['state']=='AUDIT_PASS' and fixed.sha(OUT/'estimate/RESULT.json')==a['sha']
        files=[AUTH,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('T999 READBACK',len(files),a['offset_supported'],a['maximum'],flush=True)
        return
    def compute():
        cold=role=='audit'
        if cold:source=s.end('estimate')
        p=read(q.OUT/'estimate/RESULT.json')
        rows=q.dataset(cold)
        assert len(rows)==192
        gpu=src.IdleGPU()
        device='cuda' if gpu.meta['enabled'] else 'cpu'
        assert cold or device=='cpu'
        result=trace.compute(rows,p,cold,gpu.check,device)
        gpu.check()
        if not cold:return result
        error=trace.compare(source,result)
        return dict(state='AUDIT_PASS',sha=fixed.sha(OUT/'estimate/RESULT.json'),
                    summary=source['summary'],offset_supported=result['offset_supported'],resource=gpu.meta,maximum=error,
                    actor_updates=0,physical=0,fit=0,missing=0,per_path=result['prefixes'],outputs=result['predictions'])
    s.l.record(OUT/role,compute)
    print('T999',role,'complete',flush=True)

if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1]
        assert role in ('prepare','estimate','audit','close')
        assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
        try:execute(role)
        except BaseException:
            if OUT.is_dir() and not (OUT/'LOCAL_READBACK.json').exists():
                write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
            raise

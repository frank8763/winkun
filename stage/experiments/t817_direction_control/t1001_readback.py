"""No simulation. Cross-check per-frame clearances and paired opportunities after exit."""
import os,time,subprocess,json,math,fcntl
from pathlib import Path
import numpy as np
import t1001_trial
import t992_trial as s
from t992_trial import OUT,AUTH,plan,fixed,base,guard,t,read,write
from t969_analysis import query_gpu,UUID
D=base.DOC;R=fixed.RUNS;E=Path(__file__).resolve().parent
EXPECTED=os.environ.get('T1001_SHA')
REPORT=R/'t1001_report'

class IdleGPU:
    def __init__(self):
        self.meta=query_gpu();self.last=0.
        if self.meta['enabled']:
            import torch
            torch.set_num_threads(1)
            torch.cuda.set_per_process_memory_fraction(.3,0)
            self.meta.update(device=torch.cuda.get_device_name(),samples=0)
            self.check()
    def check(self):
        guard()
        if self.meta['enabled'] and time.monotonic()-self.last>=.75:
            pids=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
            assert set(map(int,pids.split()))<={os.getpid()},'GPU acquired by another process'
            self.meta['samples']+=1
            self.last=time.monotonic()

def retired_service():
    d=read(AUTH)
    return (d['service_pid'],d['service_ticks'])
def prior():
    SERVICE=retired_service()
    assert fixed.sha(AUTH)==EXPECTED and fixed.base.service.startticks(*SERVICE[:1])!=SERVICE[1]
    s.leases.verify_inputs(read(AUTH));t.check_receipt(OUT/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    procs={}
    for f in sorted(OUT.rglob('START.json')):
        r=read(f);assert r['auth']==EXPECTED and fixed.base.service.startticks(r['pid'])!=r['ticks']
        procs[str(f.parent.relative_to(OUT))]=[r['pid'],r['ticks'],r['cpu']]
    assert len(procs)==40
    a=s.end('audit');score=s.end('score')
    assert a['state']=='AUDIT_PASS' and not a['actor_updates'] and not a['missing']
    assert a['score_sha']==fixed.sha(OUT/'score/RESULT.json') and score['analysis']==a['analysis']
    return a,score,procs

def verify():
    SERVICE=retired_service()
    a,score,procs=prior()
    result=plan.check.verify(OUT,AUTH,guard,SERVICE)
    assert result['state']=='COLD_RECOUNT_PASS'
    support=a['analysis']['support']
    assert result['reverse_ids']==support['reverse']
    assert result['reverse_near_history']==len(support['informative'])
    assert result['same_ids']==support['same']
    assert result['active']==support['active'] and result['both_active']==len(support['both'])
    assert result['observed']==support['observed'] and result['totals']==a['totals']
    assert result['by_arm']==a['analysis']['by_arm']
    ok=(result['observed']==192 and support['valid']==192 and
        all(len(ids)>=8 for ids in result['qualifying_families'].values()) and not a['totals']['boundary'])
    assert ok==support['eligible']
    gpu=IdleGPU()
    if gpu.meta['enabled']:import torch
    frames=0
    for v in score['rows']:
        gpu.check()
        _,b,g=plan.load(fixed.ROOT/v['source'])
        assert np.array_equal(g[1:,:2],b[:,:2])
        matrix=g[:,20:23].copy()
        if gpu.meta['enabled']:
            x=torch.tensor(matrix,device='cuda')
            assert np.array_equal(x.amin(0).cpu().numpy(),matrix.min(0))
            assert np.array_equal(x.amin(1).cpu().numpy(),matrix.min(1))
        frames+=len(g)
    assert frames==a['physics']+a['totals']['n']
    if gpu.meta['enabled']:gpu.meta.update(frames=frames,peak_bytes=torch.cuda.max_memory_allocated())
    return dict(**result,eligible=ok,gpu=gpu.meta,frames=frames,service=SERVICE)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not REPORT.exists() and not s.cal.resource()['overlap']
        data=verify()
        REPORT.mkdir()
        write(REPORT/'DETAIL.json',data)
        files=[Path(__file__).resolve(),Path(plan.check.__file__),OUT/'LOCAL_READBACK.json',REPORT/'DETAIL.json',
               OUT/'audit/RESULT.json',OUT/'score/RESULT.json',AUTH,s.PROTO,s.SOURCES,D/'T998_RATE_PROTOCOL.md',
               E/'t1001_trial.py',E/'t992_trial.py']
        t.receipt(files,REPORT/'LOCAL_READBACK.json')
        print({k:v for k,v in data.items() if k not in ('families','resources','informative_ids','same_ids','reverse_ids','qualifying_families')})

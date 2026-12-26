"""One-shot post hoc mechanism audit of the sealed T1003 prefixes."""
import fcntl,json,math,os,sys,time,traceback,shutil,subprocess
from pathlib import Path
import numpy as np
import t1005_beams as beams
import t1005_signal as sig
import t1005_stats as stats
from t1003_readback import E,R,D,s,fixed,t,base,read,write
from t969_analysis import query_gpu,UUID
from t990_confirm import _ledger
from t996_trace import SHAPES
from t999_head import vector,scalar

OUT=R/'t1005_signal'
AUTH=D/'T1005_SIGNAL_AUTHORIZATION.json'
PROTO=D/'T1005_SIGNAL_PROTOCOL.md'
ENTRY=Path(__file__).resolve()
SERVICE=fixed.base.service
CPUS=s.workers.topology()
FILES=[ENTRY,PROTO,Path(beams.__file__),Path(sig.__file__),Path(stats.__file__),E/'t1005_chain.sh',
       E/'t990_confirm.py',E/'t988_workers.py',E/'t934_workers.py',E/'t913_pilot.py',E/'t917_learn.py',
       E/'t999_head.py',E/'t996_trace.py',E/'t986_memory.py',E/'t965_policy.py',E/'t1003_readback.py',
       E/'t988_pairs.py',E/'t992_trial.py',E/'t1003_trial.py',E/'t969_analysis.py',E/'t905_panel.py',
       Path(fixed.base.resources.resource_isolation.__file__),Path(s.leases.__file__),
       fixed.ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py',
       D/'T1004_RISK_READOUT_RESULTS.md',D/'T1003_RISK_READOUT_PROTOCOL.md',D/'T1001_TIMING_REP_PROTOCOL.md']
s.pilot.OUT,s.pilot.AUTH=OUT,AUTH


def guard():
    s.guard()
    assert shutil.disk_usage(R).free>40*2**30


def compare(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        return max((compare(v,b[k],path+'/'+str(k)) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b),path
        return max((compare(v,w,path+'/'+str(j)) for j,(v,w) in enumerate(zip(a,b))),default=0.)
    if isinstance(a,float):
        err=abs(a-b)
        assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8),(path,a,b,err)
        return err
    assert a==b,(path,a,b)
    return 0.


def synthetic():
    for deg,expect in [(134,False),(144,False),(155,True),(-175,True)]:
        pos=[.48+math.cos(math.radians(deg)),math.sin(math.radians(deg))]
        assert all(beams.outside(pos,[0,0,0],.2,c)==expect for c in (False,True))
    seq=np.zeros((6,120));seq[:,50]=1.;seq[:,:48]=1.
    for k in range(6):
        center=np.array([.62,1.-.04*k])
        along=np.c_[np.cos(beams.ANGLE),np.sin(beams.ANGLE)]@center
        disc=along**2-center@center+.22**2
        ok=(along>0)&(disc>0)
        seq[k,:48][ok]=(along[ok]-np.sqrt(disc[ok]))/6.
    for c in (False,True):
        assert abs(beams.geo(seq,0,c)-5.)<1e-8 and beams.geo(seq,1,c) is None
    rng=np.random.default_rng(1005)
    p=[rng.normal(0,.11,shape) for shape in SHAPES]
    x=rng.normal(0,.3,(2,6,59));u=np.array([[[-.2,.01],[.3,.01]],[[-.12,.02],[.21,.02]]])
    ids=rng.integers(-1,3,size=(2,6,48))
    left=sig.mix(x,u,ids,0,1,0,False);right=sig.mix(x,u,ids,0,1,0,True)
    for a,b in zip(left,right):assert np.array_equal(a,b)
    for a,b in zip(sig.series(p,left[0],False,'cpu'),sig.series(p,right[0],True,'cpu')):
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
    for a,b in zip(vector(p,*left[:2],'history'),scalar(p,*right[:2],'history','cpu')):
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
    d=np.array([int(bool(m&1))+2*int(bool(m&2))+3*int(bool(m&4)) for m in range(8)])
    for c in (False,True):np.testing.assert_allclose(sig.credit(d,c),[.5,1.,1.5])
    return dict(synthetic_pass=True,blind=True,geometry=True,mixture=True,credit=True,gru=True)


def prepare():
    assert not OUT.exists() and not AUTH.exists() and s.workers._resources()[0]==s.workers.CORES
    assert s.workers.topology()==s.smt.topology()
    pins={}
    previous=D/'T1004_RISK_READOUT_AUTHORIZATION.json'
    for path,digest in [(previous,'16fb1d5df0f2187ee03f37dbcd4a125a27e475d3e8766c7a6e295433dc22f7fe'),
       (beams.SOURCE,'0c64401576339e5c1bb9dcc033814ed59c735492409bf60006c26c9a31d7726e'),
       (R/'t1004_risk_evidence/LOCAL_READBACK.json','a13190ae3901d9fe46e14f1da1f2940fc7127f2ca54aaee822d91576d7dfc1c3'),
       (beams.RAW/'LOCAL_READBACK.json','7f2120187247ad4ee44516e6cd289df321b8d53198e2a44166660949797551dc'),
       (sig.MODEL,'7c79ad3adb2aabd584bee6b28fc4c45dde27a90985eaaa58f08b2ca8e63b7f55'),
       (sig.OLD,'36f2b6b5479d9cbb19c29f7962624146c2383842166bcea364bd698d793fece4'),
       (sig.BOUND,'f0b70ff0d9db6e8ed97b0e51e90d0211db7cbe9b3f9c680b631c9ffaa5da5d5b'),
       (sig.BASE,'3cb72e9f0e1b5e700677615699eb496a8348a3bb7c18b49829f5f70975aabfba'),
       (s.FIT,'19a93bc9175647a957cbfb9c0fe1397164253f5d357a76a29b531b0a2b151ae1')]:
        assert fixed.sha(path)==digest
        pins[base.pin(path)]=digest
    for path in [previous,beams.SOURCE]:
        d=read(path)
        assert SERVICE.startticks(d['service_pid'])!=d['service_ticks']
    for folder in (beams.RAW,R/'t1003_report',sig.BOUND.parents[1],R/'t1004_risk_evidence'):
        p=folder/'LOCAL_READBACK.json'
        t.check_receipt(p);pins[base.pin(p)]=fixed.sha(p)
        for row in read(p)['members']:
            assert pins.setdefault(row['path'],row['sha256'])==row['sha256']
        for start in folder.rglob('START.json'):
            proc=read(start)
            assert SERVICE.startticks(proc['pid'])!=proc['ticks']
    for z in [sig.BOUND,sig.MODEL,sig.OLD]:
        a=z.parents[1]/'audit/RESULT.json'
        assert read(a)['state']=='AUDIT_PASS' and read(a)['sha']==fixed.sha(z)
        pins[base.pin(a)]=fixed.sha(a)
    for f in FILES:assert pins.setdefault(base.pin(f),fixed.sha(f))==fixed.sha(f)
    assert read(beams.RAW/'audit/RESULT.json')['score_sha']==fixed.sha(beams.RAW/'score/RESULT.json')
    guard()
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(inputs=pins,service_pid=pid,service_ticks=SERVICE.startticks(pid),cpus=CPUS,
        support='T1003 post hoc only',max_seconds=3600,bytes_max=64*2**20,actor_updates=0,
        optimizer_steps=0,physical_steps=0,solves_for_learning=0,pairs=192,old_episodes_per_path=576,
        preflight='zero,verify',resource=s.cal.resource()))
    OUT.mkdir()
    print('REGISTERED',len(pins),fixed.sha(AUTH),flush=True)


def assemble(role):
    data=[]
    for k in range(16):
        block=s.end(f'{role}/slot{k}')
        assert block['cpu']==CPUS[k] and block['episodes']==36
        data.extend(block['rows'])
    result=sorted(data,key=lambda r:int(r['key'][1:]))
    assert [r['key'] for r in result]==[f'L{i:02d}' for i in range(192)]
    return result


def gpu_guard(meta):
    guard()
    if not meta['enabled']:return
    data=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
    assert set(map(int,data.split()))<={os.getpid()}
    meta['checks']+=1


def compute(cold):
    role='cold' if cold else 'raw'
    left=assemble(role)
    meta=query_gpu() if cold else dict(enabled=False,reason='NumPy')
    device='cpu'
    if meta['enabled']:
        import torch
        torch.set_num_threads(1)
        meta['checks']=0
        gpu_guard(meta)
        torch.cuda.set_per_process_memory_fraction(.18,0)
        device='cuda'
        meta['device']=torch.cuda.get_device_name()
    rows=sig.evaluate(left,cold,device,lambda:gpu_guard(meta))
    gpu_guard(meta)
    if device=='cuda':
        meta['peak_bytes']=torch.cuda.max_memory_allocated()
    summary=stats.summarize(rows,cold,guard)
    if not cold:return dict(rows=rows,summary=summary)
    observed=s.end('estimate')
    err1=compare(assemble('raw'),left)
    err2=compare(observed['rows'],rows)
    err3=compare(observed['summary'],summary)
    logs={}
    for r in ('raw','cold'):
        measures=read(OUT/r/'SAMPLING.json')
        _ledger(OUT/r,measures)
        logs[r]=measures
    return dict(state='AUDIT_PASS',summary=summary,gpu=meta,resources=logs,
            maximum=max(err1,err2,err3),errors=[err1,err2,err3],episodes_per_path=576,
            sha=fixed.sha(OUT/'estimate/RESULT.json'),actor_updates=0,optimizer_steps=0,physical=0,missing=0)


def stage(role):
    guard()
    if role=='prepare':return prepare()
    spec=read(AUTH)
    assert SERVICE.startticks(spec['service_pid'])==spec['service_ticks'] and int(os.environ['STAGE_SERVICE_PID'])==spec['service_pid']
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    for i,(f,h) in enumerate(spec['inputs'].items()):
        if i%128==0:guard()
        assert fixed.sha(fixed.ROOT/f)==h
    if role=='close':
        a=s.end('audit')
        assert a['state']=='AUDIT_PASS' and fixed.sha(OUT/'estimate/RESULT.json')==a['sha']
        files=[AUTH,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<60*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['maximum'],flush=True)
        return
    def do():
        if role in ('zero','verify'):return synthetic()
        if role in ('raw','cold'):
            data=s.workers.supervise(OUT/role,spec,role,ENTRY)
            return dict(episodes=sum(r['episodes'] for r in data),workers=len(data))
        assert s.end('cold' if role=='audit' else 'raw')['episodes']==576
        return compute(role=='audit')
    s.l.record(OUT/role,do)
    print(role,'PASS',flush=True)


if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        s.workers.worker(sys.argv[2],int(sys.argv[3]),beams.work)
    else:
        assert role in ('prepare','zero','verify','raw','estimate','cold','audit','close')
        with (R/'.stage_writer.lock').open('rb') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            try:stage(role)
            except BaseException:
                if OUT.exists():write(OUT/f'FAIL_{role}.json',dict(error=traceback.format_exc()))
                raise

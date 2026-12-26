"""Fixed split from three archived sources; fresh T1006 read-only test."""
import fcntl,json,math,os,sys,traceback,shutil,datetime
from pathlib import Path
import numpy as np
import t1007_features as feat
import t1007_model as model
import t1007_stats as stats
import t1006_pending as origin
from t1006_readback import E,R,D,t,s,fixed,read,write,base,REPORT,IdleGPU
from t990_confirm import _ledger
OUT=R/'t1007_split'
AUTH=D/'T1007_SPLIT_AUTHORIZATION.json'
ENTRY=Path(__file__).resolve()
CHAIN=ENTRY.with_name('t1007_chain.sh')
SEAL=D/'T1007_CODE_LOCK.json'
PIN='5dd5410d733383b02f7ff6bab7caa7f2e0469b1127fea4ff1aedfe21c8631184'
PRIOR=['10ba7b6d021380ed3208d9f3b44842620b60a71e41841f130cd2680802392262',
       '8c8def497b53a1fbf573778e6e4beb743f7a8ffea5bf17989b533ba98bc94220',
       '7f2120187247ad4ee44516e6cd289df321b8d53198e2a44166660949797551dc']
FILES=[ENTRY,CHAIN,E/'t1006_handoff.sh',D/'T1007_SPLIT_SPEC.md',s.PROTO,s.SOURCES,origin.DOC,
       E/'t1006_post.py',E/'t1006_pending.py',E/'t1006_readback.py',E/'t1006_trial.py',
       E/'t1007_features.py',E/'t1007_stats.py',E/'t1007_model.py',E/'t1005_beams.py',E/'t1003_readback.py',
       E/'t1003_trial.py',E/'t999_head.py',E/'t996_trace.py',E/'t992_trial.py',E/'t992_pairs.py',E/'t992_confirm.py',
       E/'t990_confirm.py',E/'t988_pairs.py',E/'t988_workers.py',E/'t934_workers.py',E/'t913_pilot.py',E/'t917_learn.py',
       E/'t969_analysis.py',Path(fixed.base.resources.resource_isolation.__file__),Path(s.leases.__file__),
       D/'T1005_SIGNAL_PROTOCOL.md',D/'T1005_SIGNAL_RESULTS.md',D/'T998_RATE_PROTOCOL.md',E/'t997_speed.py']
CPUS=s.workers.topology()
s.pilot.OUT,s.pilot.AUTH=OUT,AUTH
N=feat.N
roles=('zero','verify','raw','estimate','cold','audit','close')
def guard():
    s.guard()
    assert shutil.disk_usage(R).free>40*2**30

def plain(x):
    return json.loads(json.dumps(x,allow_nan=False,default=lambda v:v.item()))

def compare(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        return max((compare(v,b[k],path+'/'+str(k)) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b),path
        return max((compare(v,w,path+'/'+str(i)) for i,(v,w) in enumerate(zip(a,b))),default=0.)
    if isinstance(a,float):
        assert isinstance(b,(float,int)) and math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-7),(path,a,b)
        return abs(a-b)
    assert a==b,(path,a,b)
    return 0.

def pin_files():
    return {base.pin(f):fixed.sha(f) for f in FILES}

def prepare():
    assert not OUT.exists() and not AUTH.exists()
    assert datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).replace(tzinfo=None)<datetime.datetime(2026,12,16,15)
    assert os.sched_getaffinity(0)=={14} and s.workers._resources()[0]==s.workers.CORES
    assert CPUS==s.smt.topology() and feat.RAW==origin.OUT
    assert fixed.sha(SEAL)==os.environ['T1007_LOCK'] and read(SEAL)['inputs']==pin_files()
    assert fixed.sha(origin.PIN)==PIN and fixed.sha(origin.AUTH)==origin.EXPECTED
    assert fixed.sha(model.MODEL)=='7c79ad3adb2aabd584bee6b28fc4c45dde27a90985eaaa58f08b2ca8e63b7f55'
    h=origin.check();origin.retire(h['service_pid'],h['service_ticks'])
    assert (h['service_pid'],h['service_ticks'])==(30944,'598933')
    proof=read(REPORT/'DETAIL.json')
    assert proof['state']=='COLD_RECOUNT_PASS' and proof['auth']==origin.EXPECTED and proof['eligible']
    assert proof['receipt']['sha256']==fixed.sha(feat.RAW/'LOCAL_READBACK.json')
    assert proof['processes']==40 and proof['service']==[30944,'598933']
    pins=pin_files()
    def pin(f):
        k=base.pin(f);sha=fixed.sha(f)
        assert pins.setdefault(k,sha)==sha
    for f in [SEAL,origin.PIN,origin.AUTH,model.MODEL,model.MODEL.parents[1]/'audit/RESULT.json',s.FIT]:pin(f)
    assert read(model.MODEL.parents[1]/'audit/RESULT.json')['sha']==fixed.sha(model.MODEL)
    for folder,h in zip(feat.SETS[:3],PRIOR,strict=True):assert fixed.sha(folder/'LOCAL_READBACK.json')==h
    for folder in (*feat.SETS,REPORT):
        guard()
        rec=folder/'LOCAL_READBACK.json'
        t.check_receipt(rec);pin(rec)
        for r in read(rec)['members']:assert pins.setdefault(r['path'],r['sha256'])==r['sha256']
        for f in folder.rglob('START.json'):
            j=read(f);origin.retire(j['pid'],j['ticks'])
        if folder!=REPORT:
            q=read(folder/'audit/RESULT.json')
            assert q['state']=='AUDIT_PASS' and q['score_sha']==fixed.sha(folder/'score/RESULT.json')
            assert q['totals']['n']==576 and not q['missing']
    assert sum(f.stat().st_size for folder in (origin.ORIGINAL,feat.RAW,REPORT) for f in folder.rglob('*') if f.is_file())<=960*2**20
    pid=int(os.environ['STAGE_SERVICE_PID'])
    guard()
    write(AUTH,dict(inputs=pins,service_pid=pid,service_ticks=fixed.base.service.startticks(pid),
        cpus=CPUS,resource=s.cal.resource(),max_seconds=5400,stage_seconds=900,physical_steps=0,actor_updates=0,
        optimizer_steps=0,bytes_max=64*2**20,four_output_solves_per_path=5,synthetic_solves_per_path=5,
        training=[p.name for p in feat.SETS[:3]],test=feat.RAW.name,episodes_per_path=2304,bootstrap_seed=2026121607,
        roles=roles,code_lock=fixed.sha(SEAL),test_receipt=proof['receipt']['sha256']))
    OUT.mkdir()
    print('REGISTERED',len(pins),fixed.sha(AUTH),flush=True)

def fake():
    rng=np.random.default_rng(10107)
    rows=[]
    for k in range(4*N):
        i=k%N
        v=rng.normal(size=feat.DIMS)
        gap=rng.uniform(.005,.18,(2,2))
        # Borderline and reversed endpoints, plus an exactly missing observation.
        if k>=3*N:
            gap=[[.075,.09],[.03,.06]] if i%4<2 else [[.03,.062],[.085,.11]]
            gap=np.array(gap)
        rows.append(dict(index=i,key=f'L{i:02d}',feature=None if k in (42,3*N+14) else v.tolist(),
            prefix=.12,ids=np.full((6,48),-1).tolist(),center=bool(i%2),
            safe=(gap.min(1)>=.05).tolist(),cost=np.clip(1.-gap.min(1)/.1,0.,1.).tolist(),gaps=gap.tolist(),
            speed_windows=[[.1,.1],[.1,.07],[.1,.15]]))
    return rows

def compute(rows,cold,synthetic=False):
    gpu=IdleGPU() if cold and not synthetic else None
    device='cuda' if gpu and gpu.meta['enabled'] else 'cpu'
    watch=gpu.check if gpu else guard
    by,raw,weights=model.forecast(rows,cold,device,watch,synthetic)
    if synthetic:by['T998']=np.zeros(N)
    watch()
    stats_out=stats.evaluate(rows[3*N:],by,raw,cold,guard)
    assert all(len(raw[k])==N for k in model.FITTED)
    res=plain(dict(**stats_out,raw=raw,weights=weights))
    if device=='cuda':
        import torch
        gpu.meta.update(peak_bytes=torch.cuda.max_memory_allocated())
    return res,gpu.meta if gpu else {'enabled':False}

def synthetic(cold):
    role='verify' if cold else 'zero'
    rows=plain(fake());res,_=compute(rows,cold,True)
    assert res['weights']['split']['missing']==[42,590]
    assert res['summary']['sides']['front']['reverse_unswitched']['n']==96
    assert res['summary']['sides']['rear']['same_all']['n']==96
    assert res['summary']['start']['all']['arms']['T998']['low_only']['ties']==96
    assert not res['summary']['passed']
    f=OUT/role/'SYNTHETIC.json';write(f,res);assert read(f)==res
    if cold:print('SYNTHETIC_ERROR',compare(read(OUT/'zero/SYNTHETIC.json'),res),flush=True)
    return dict(synthetic=True,solves=5,starts=N,missing=True,paired=True,roundtrip=True)

def assemble(role):
    rows=[]
    for i in range(16):
        block=s.end(f'{role}/slot{i}')
        assert block['cpu']==CPUS[i] and block['episodes']==144
        rows.extend(block['rows'])
    keys=[(p.name,i) for p in feat.SETS for i in range(N)]
    by={(x['dataset'],x['index']):x for x in rows}
    assert len(by)==len(rows)==len(keys) and set(by)==set(keys)
    return [by[k] for k in keys]

def audit():
    a=assemble('raw');b=assemble('cold')
    left=s.end('estimate');right,gpu=compute(b,True)
    errors=[compare(a,b),compare(left,right)]
    for arm,x in left['prediction'].items():
        assert list(map(stats.sign,x))==list(map(stats.sign,right['prediction'][arm]))
        for edge in left['edges']:
            j,k=edge['a'],edge['b']
            y=right['prediction'][arm]
            assert stats.sign((x[k]-x[j])*.5)==stats.sign((y[k]-y[j])*.5)
    physical=read(REPORT/'DETAIL.json')
    for key in ('same','reverse'):
        assert [r['edge'] for r in right['edges'] if r['group']==key]==physical[key+'_ids']
    assert right['summary']['start']['all']['arms']['direct']['low_only']['n']+right['summary']['start']['all']['arms']['direct']['high_only']['n']==physical['safety_flips']
    logs={}
    for role in ('raw','cold'):
        logs[role]=read(OUT/role/'SAMPLING.json');_ledger(OUT/role,logs[role])
    return dict(state='AUDIT_PASS',summary=right['summary'],maximum=max(errors),errors=errors,gpu=gpu,
        resources=logs,sha=fixed.sha(OUT/'estimate/RESULT.json'),missing=0,
        no_geometry=right['weights']['split']['missing'],clipped=right['weights']['split']['clipped'],
        episodes_per_path=2304,solves_per_path=5,actor_updates=0,optimizer_steps=0,physics=0,remote_readback=False)

def stage(role):
    guard()
    if role=='prepare':return prepare()
    spec=read(AUTH)
    assert fixed.base.service.startticks(spec['service_pid'])==spec['service_ticks'] and spec['service_pid']==int(os.environ['STAGE_SERVICE_PID'])
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    assert spec['code_lock']==fixed.sha(SEAL) and read(SEAL)['inputs']==pin_files()
    if role!='zero':s.end(roles[roles.index(role)-1])
    for i,(k,h) in enumerate(spec['inputs'].items()):
        if i%128==0:guard()
        assert fixed.sha(fixed.ROOT/k)==h,k
    if role=='close':
        a=s.end('audit')
        assert a['state']=='AUDIT_PASS' and fixed.sha(OUT/'estimate/RESULT.json')==a['sha']
        files=[AUTH,SEAL,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<58*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['maximum'],a['summary']['gate'],flush=True)
        return
    def run():
        if role in ('zero','verify'):return synthetic(role=='verify')
        if role in ('raw','cold'):
            work=s.workers.supervise(OUT/role,spec,role,ENTRY)
            return dict(episodes=sum(r['episodes'] for r in work),workers=len(work))
        if role=='estimate':
            assert s.end('raw')['episodes']==2304
            return compute(assemble('raw'),False)[0]
        assert role=='audit' and s.end('cold')['episodes']==2304
        return audit()
    s.l.record(OUT/role,run)
    print(role,'PASS',flush=True)

if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        s.workers.worker(sys.argv[2],int(sys.argv[3]),feat.extract)
    else:
        assert role in ('prepare',*roles)
        with (R/'.stage_writer.lock').open('rb') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            try:stage(role)
            except BaseException:
                if OUT.exists():write(OUT/f'FAIL_{role}.json',dict(error=traceback.format_exc()))
                raise

"""Panel G. Frozen clearance residual pairs vs the exact product of marginals."""
import fcntl,json,math,os,sys,traceback,shutil,datetime
from pathlib import Path
import numpy as np
import t1007_features as feat
import t1007_model as model
from t1025_stats import scoring,gate
import t1012_mlp as mlp
import t1009_frozen as frozen
import t1024_readback as src
from t1024_readback import E,R,D,t,s,fixed,read,write,base,REPORT,IdleGPU
from t990_confirm import _ledger
from t1023_law import law
JOINT=R/'t1023_joint/JOINT.json'
JOINT_SHA='0e96571fcb50077495d9686147110720b84685f89c4153627a19bd88d4284b56'
def joint_check():
    rec=JOINT.parent/'LOCAL_READBACK.json'
    assert fixed.sha(rec)=='4db861492241ca1a5bd210cd702c0c17da23661915553e7b7513ea938152b4e6'
    t.check_receipt(rec)
    assert fixed.sha(JOINT)==JOINT_SHA==read(JOINT.parent/'AUDIT.json')['weights']
    assert read(JOINT)['base_sha']==frozen.SHA
feat.RAW=src.OUT
feat.SETS=(feat.RAW,)
OUT=R/'t1025_transfer'
AUTH=D/'T1025_TRANSFER_AUTHORIZATION.json'
ENTRY=Path(__file__).resolve()
CHAIN=ENTRY.with_name('t1025_chain.sh')
SEAL=D/'T1025_CODE_LOCK.json'
PIN='45684ce718d93b69bf7e8157f83a918bce1fcc96fc688e947485601ca23301bd'
FILES=[ENTRY,CHAIN,E/'t1023_law.py',E/'t1023_joint.py',JOINT,JOINT.parent/'LOCAL_READBACK.json',D/'T1023_JOINT_AUTHORIZATION.json',
       E/'t1012_mlp.py',E/'t1010_direct.py',E/'t1025_report.py',E/'t1025_check.py',D/'T1010_DIRECT_PROTOCOL.md',D/'T1011_TIMING_PROTOCOL.md',
D/'T1010_DIRECT_AUTHORIZATION.json',R/'t1010_direct/LOCAL_READBACK.json',mlp.WEIGHTS,s.PROTO,s.SOURCES,D/'T1007_SPLIT_SPEC.md',
       E/'t1009_frozen.py',E/'t1025_stats.py',E/'t1024_trial.py',E/'t1024_pairs.py',E/'t1024_confirm.py',
       E/'t1024_readback.py',E/'t1007_features.py',E/'t1007_model.py',E/'t1007_stats.py',E/'t1005_beams.py',
       E/'t1006_pending.py',E/'t1006_trial.py',E/'t1006_readback.py',E/'t1003_readback.py',E/'t1003_trial.py',
       E/'t999_head.py',E/'t996_trace.py',E/'t992_trial.py',E/'t992_pairs.py',E/'t990_confirm.py',E/'t988_pairs.py',
       E/'t988_workers.py',E/'t934_workers.py',E/'t913_pilot.py',E/'t917_learn.py',E/'t969_analysis.py',
       Path(fixed.base.resources.resource_isolation.__file__),Path(s.leases.__file__),
       D/'T1007_SPLIT_RESULTS.md',D/'T1007_CODE_LOCK.json',D/'T1007_SPLIT_AUTHORIZATION.json']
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
    joint_check()
    assert fixed.sha(mlp.WEIGHTS)==mlp.SHA and read(mlp.WEIGHTS.parent/'AUDIT.json')['weights']==mlp.SHA
    t.check_receipt(mlp.WEIGHTS.parent/'LOCAL_READBACK.json')
    assert fixed.sha(mlp.WEIGHTS.parent/'LOCAL_READBACK.json')=='8d4b588cc09a72590004dd7e7697eb5e7d5c855dada50d92b7f2165a4236f54c'
    assert os.sched_getaffinity(0)=={14} and s.workers._resources()[0]==s.workers.CORES
    assert CPUS==s.smt.topology() and feat.RAW==src.OUT
    assert fixed.sha(SEAL)==os.environ['T1025_LOCK'] and read(SEAL)['inputs']==pin_files()
    assert fixed.sha(src.AUTH)==PIN and fixed.sha(frozen.WEIGHTS)==frozen.SHA
    assert fixed.sha(model.MODEL)=='7c79ad3adb2aabd584bee6b28fc4c45dde27a90985eaaa58f08b2ca8e63b7f55'
    assert fixed.sha(frozen.PREV/'LOCAL_READBACK.json')=='35b7f80e1e85f491ad41b392d3b3b0da7bfb55b1c4f4e19595740cc495702017'
    for b in [src.AUTH,D/'T1023_JOINT_AUTHORIZATION.json']:
        a=read(b)
        assert fixed.base.service.startticks(a['service_pid'])!=a['service_ticks']
    proof=read(REPORT/'DETAIL.json')
    assert proof['state']=='COLD_RECOUNT_PASS' and proof['auth']==PIN and proof['eligible']
    assert proof['receipt']['sha256']==fixed.sha(feat.RAW/'LOCAL_READBACK.json')
    assert proof['processes']==40 and proof['service']==[114643,'3384688']
    pins=pin_files()
    def pin(f):
        k=base.pin(f);sha=fixed.sha(f)
        assert pins.setdefault(k,sha)==sha
    for f in [SEAL,src.AUTH,frozen.WEIGHTS,model.MODEL,model.MODEL.parents[1]/'audit/RESULT.json',s.FIT]:pin(f)
    assert read(model.MODEL.parents[1]/'audit/RESULT.json')['sha']==fixed.sha(model.MODEL)
    for folder in (feat.RAW,REPORT,frozen.PREV):
        guard()
        rec=folder/'LOCAL_READBACK.json';t.check_receipt(rec);pin(rec)
        for r in read(rec)['members']:assert pins.setdefault(r['path'],r['sha256'])==r['sha256']
        for f in folder.rglob('START.json'):
            j=read(f);assert fixed.base.service.startticks(j['pid'])!=j['ticks']
    q=read(feat.RAW/'audit/RESULT.json');p=read(frozen.PREV/'audit/RESULT.json')
    assert q['state']==p['state']=='AUDIT_PASS' and p['sha']==frozen.SHA and p['summary']['passed']
    assert q['score_sha']==fixed.sha(feat.RAW/'score/RESULT.json') and q['totals']['n']==576 and not q['missing']
    assert sum(f.stat().st_size for folder in (feat.RAW,REPORT) for f in folder.rglob('*') if f.is_file())<=960*2**20
    pid=int(os.environ['STAGE_SERVICE_PID'])
    guard()
    write(AUTH,dict(inputs=pins,service_pid=pid,service_ticks=fixed.base.service.startticks(pid),
        cpus=CPUS,resource=s.cal.resource(),max_seconds=5400,stage_seconds=900,physical_steps=0,actor_updates=0,
        optimizer_steps=0,bytes_max=52*2**20,four_output_solves_per_path=0,synthetic_solves_per_path=0,
        training=[],joint_sha=JOINT_SHA,direct_mlp_sha=mlp.SHA,weights_sha=frozen.SHA,test=feat.RAW.name,episodes_per_path=576,bootstrap_seed=2026121625,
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
    return rows[-N:]

def noisy(rows,cold,watch):
    output=[]
    for i,r in enumerate(rows):
        if i%8==0:watch()
        pack=np.array(r['pack']);x=np.zeros((6,120))
        x[:,:57]=pack[:,:57]
        x[:,117:119]=pack[:,57:]
        rng=np.random.default_rng(2026121625+i//4)
        if cold:
            for h in range(6):
                for k in range(48):
                    d=(1-pack[h,k])*6;delta=rng.standard_normal()*.001
                    x[h,k]=min(6.,max(0.,d+delta))/6 if d<6 else 1.
        else:
            orig=6*(1-pack[:,:48])
            x[:,:48]=np.where(orig<6,np.clip(orig+rng.standard_normal((6,48))*.001,0.,6.),orig)/6
        q=feat.observation(x,np.array(r['commands']),cold)
        output.append(dict(r,feature=q))
    return output
def compute(rows,cold,synthetic=False):
    gpu=IdleGPU() if cold and not synthetic else None
    device='cuda' if gpu and gpu.meta['enabled'] else 'cpu'
    watch=gpu.check if gpu else guard
    if synthetic:
        resid=np.random.default_rng(2026).normal(0,.003,(48,4))
        weights=dict(mean=[0.]*21,scale=[1.]*21,coef=np.random.default_rng(1625).normal(0,.002,(253,4)).tolist())
        weights['coef'][0]=[.04,.06,.05,.05]
    else:
        assert fixed.sha(JOINT)==JOINT_SHA
        record=read(JOINT);resid=np.asarray(record['residual'])
        assert resid.shape==(576,4) and record['base_sha']==fixed.sha(frozen.WEIGHTS)
        weights=read(frozen.WEIGHTS)['weights']['split']
    out={}
    for mode,test in [('clean',rows),('noise',rows if synthetic else noisy(rows,cold,watch))]:
        watch();mu,sd,B=[np.array(weights[k]) for k in ['mean','scale','coef']]
        missing=[i for i,r in enumerate(test) if r['feature'] is None]
        x=np.asarray([r['feature'] if r['feature'] is not None else mu for r in test])
        if cold:
            import torch as T
            X=T.tensor(x,dtype=T.float64,device=device)
            Z=((X-T.tensor(mu,device=device))/T.tensor(sd,device=device)).clamp(-4.,4.)
            j,k=T.triu_indices(21,21,device=device)
            F=T.cat([T.ones_like(Z[:,:1]),Z,Z[:,j]*Z[:,k]],1)
            gap=(F@T.tensor(B,device=device)).cpu().numpy()
        else:
            a,b=np.triu_indices(21);z=np.clip((x-mu)/sd,-4,4)
            gap=np.c_[np.ones(N),z,z[:,a]*z[:,b]]@B
        if missing:gap[missing]=[.05]*4 if synthetic else frozen.fallback('split',cold)
        split=model.decode(gap,'split',cold)
        net=mlp.predict(test,cold,device,watch,synthetic)
        info=law(gap,resid,cold,device,watch)
        pred={'split':split,'mlp':net,'joint':info['mean'],'independent':info['mean'].copy()}
        z=scoring(test,pred,info,missing,cold)
        z.update(pred={k:v.tolist() for k,v in pred.items()},law={k:v.tolist() for k,v in info.items()},gaps=gap.tolist(),feature=[r['feature'] for r in test])
        out[mode]=z
    out['gate']=gate(out)
    if device=='cuda':gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    return plain(out),gpu.meta if gpu else {'enabled':False}
def synthetic(cold):
    role='verify' if cold else 'zero'
    rows=plain(fake());res,_=compute(rows,cold,True)
    assert res['clean']['missing']==[14] and not res['gate']['complete']
    assert res['clean']['pairs']['front']['primary_reverse']['n']==48
    assert res['clean']['scores']['all']['split']['low']['full']['n']==96
    assert len(res['clean']['scores']['all']['joint']['abstain'])==20
    f=OUT/role/'SYNTHETIC.json';write(f,res);assert read(f)==res
    if cold:print('SYNTHETIC_ERROR',compare(read(OUT/'zero/SYNTHETIC.json'),res),flush=True)
    return dict(synthetic=True,solves=0,starts=N,missing=True,paired=True,roundtrip=True)

def assemble(role):
    rows=[]
    for i in range(16):
        block=s.end(f'{role}/slot{i}')
        assert block['cpu']==CPUS[i] and block['episodes']==36
        rows.extend(block['rows'])
    keys=[(p.name,i) for p in feat.SETS for i in range(N)]
    by={(x['dataset'],x['index']):x for x in rows}
    assert len(by)==len(rows)==len(keys) and set(by)==set(keys)
    return [by[k] for k in keys]

def audit():
    a=assemble('raw');b=assemble('cold')
    left=s.end('estimate');right,gpu=compute(b,True)
    errors=[compare(a,b),compare(left,right)]
    for mode in ('clean','noise'):
        for key,v in left[mode]['pred'].items():
            def signs(x):
                x=np.array(x);return np.sign(np.where(abs(x)<=1e-12,0.,x))
            assert np.array_equal(signs(v),signs(right[mode]['pred'][key]))
    physical=read(REPORT/'DETAIL.json')
    z=right['clean']['scores']['all']['split']
    assert z['low']['full']['n']+z['high']['full']['n']==physical['safety_flips']
    assert z['active']['full']['n']==physical['active']
    for kind in ['same','reverse']:
        assert sum(row['primary_'+kind]['n'] for row in right['clean']['pairs'].values())==physical[kind]
    logs={}
    for role in ('raw','cold'):
        logs[role]=read(OUT/role/'SAMPLING.json');_ledger(OUT/role,logs[role])
    return dict(state='AUDIT_PASS',summary=right,maximum=max(errors),errors=errors,gpu=gpu,resources=logs,
        sha=fixed.sha(OUT/'estimate/RESULT.json'),missing=0,actor_updates=0,solves_per_path=0,
        optimizer_steps=0,physics=0,episodes_per_path=576,remote_readback=False)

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
        assert sum(f.stat().st_size for f in files)<48*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['maximum'],a['summary']['gate'],flush=True)
        return
    def run():
        if role in ('zero','verify'):return synthetic(role=='verify')
        if role in ('raw','cold'):
            work=s.workers.supervise(OUT/role,spec,role,ENTRY)
            return dict(episodes=sum(r['episodes'] for r in work),workers=len(work))
        if role=='estimate':
            assert s.end('raw')['episodes']==576
            return compute(assemble('raw'),False)[0]
        assert role=='audit' and s.end('cold')['episodes']==576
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





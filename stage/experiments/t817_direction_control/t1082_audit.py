"""T1082. No fit, pre-specified eight substitutions on two historical panels."""
from pathlib import Path
import fcntl,os,sys,time,traceback,shutil
import numpy as np
import t1082_pose as model
from t1081_develop import (OUT as PRIOR,AUTH as REG,PRIOR as EARLY,
    R,D,E,s,t,guard,workers,base,fixed,_sha,_retired,_receipt,read,write,ledger,confirm,PANELS,stats)
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1082_pose'
AUTH=s.pilot.AUTH=D/'T1082_POSE_AUTHORIZATION.json'
ROLES='zero verify prefix prefixqr count countqr audit close'.split()
SRC=[HERE,E/'t1082_pose.py',E/'t1082_chain.sh',D/'T1082_POSE_PROTOCOL.md',REG,
     PRIOR/'LOCAL_READBACK.json',PRIOR/'FROZEN.json',PRIOR/'audit/RESULT.json',D/'T1075_MOTION_RESULTS.md',
     D/'T1069_ALIGNMENT_PROTOCOL.md']
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(REG)=='35f4392d561ccfb1d309281c921ff8ea5880245dbcd9844d9e520d17f83f95b9'
    assert _receipt(PRIOR,REG,guard)['sha256']=='57c657ef3ae418c83f4df564000b4327b99ef1f5e24175a7866f4ea3b7000a1b'
    a=read(REG);assert _retired(a['service_pid'],a['service_ticks'])
    for f in PRIOR.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    pins=dict(a['inputs'])
    for f in SRC+[PRIOR/k/'RESULT.json' for k in ('revisit','revisitqr')]:
        assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.synthetic()['order_invariant']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=900,bytes_max=48*2**20,cpus=workers.topology(),
        retrospective=list(PANELS),cases=list(model.KEYS),origins=[3.6,5.4],fits=0,
        physics=0,actor_updates=0,optimizer_steps=0,diagnostic_only=True))
    OUT.mkdir()
def scenes(h,tag,cold):
    p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
    return [a if tag=='T1071' else a|a['frozen'] for a in p]
def worker(work,d,role,slot):
    cold=role=='prefixqr'
    path=('revisitqr' if cold else 'revisit')+'/RESULT.json'
    early=read(EARLY/path);later=read(PRIOR/path)
    out={}
    for tag,(h,raw,src) in PANELS.items():
        p=scenes(h,tag,cold)
        out[tag]=[]
        for i in range(slot,64,16):
            guard()
            out[tag].append(model.case(i,src(i,3),p[i],early[tag]['rows'][i],later[tag],cold))
    return dict(cpu=workers.topology()[slot],items=out)
def recount(cold):
    records=s.end('prefixqr' if cold else 'prefix')
    out={}
    for tag,(h,raw,src) in PANELS.items():
        guard()
        p=scenes(h,tag,cold);ref=read(raw/'read/RESULT.json')
        z=records[tag];out[tag]={}
        for i,r in enumerate(ref):
            truth=r['arms'][3]
            assert r['i']==i==z[i]['i']
            assert abs(min(*truth['gap'],truth['third'])*1000-z[i]['observed']['whole_mm'])<1e-8
        for when in ['early','refresh']:
            tabs={}
            for k in model.KEYS:
                guard()
                seq=[a|r[when]['variants'][k] for a,r in zip(p,z,strict=True)]
                tabs[k]=(stats.scalar if cold else stats.vector)(ref,seq)
            expected=read(PRIOR/'audit/RESULT.json')['retrospective'][tag]['9']['tables']
            confirm(tabs['none'],expected['Original' if when=='early' else 'Multi'])
            out[tag][when]=dict(**model.summarize(z,when,cold),tables=tabs)
    return out
def execute(role,d):
    if role in ('zero','verify'):return model.synthetic()
    if role in ('prefix','prefixqr'):
        chunks=workers.supervise(OUT/role,d,role,HERE)
        assert [v['cpu'] for v in chunks]==workers.topology()
        out={}
        for tag in PANELS:
            items=sorted([r for v in chunks for r in v['items'][tag]],key=lambda r:r['i'])
            assert [r['i'] for r in items]==list(range(64))
            out[tag]=items
        return out
    if role in ('count','countqr'):return recount(role=='countqr')
    assert role=='audit'
    a=s.end('count');b=s.end('countqr');confirm(a,b);confirm(s.end('prefix'),s.end('prefixqr'))
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',results=b,ledger=logs,actor_updates=0,optimizer_steps=0,physics=0,
                fits=0,diagnostic_only=True,go_new_layout=False)
def main(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    d=read(AUTH)
    assert d['roles']==ROLES and time.time_ns()-d['start_ns']<d['seconds']*10**9
    assert int(os.environ['STAGE_SERVICE_PID'])==d['service_pid'] and not _retired(d['service_pid'],d['service_ticks'])
    s.leases.verify_inputs(d)
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert s.end('audit')['state']=='AUDIT_PASS'
        files=[AUTH,*SRC,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        return
    s.l.record(OUT/role,lambda:execute(role,d))


if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        workers.worker(sys.argv[2],int(sys.argv[3]),worker)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:
                main(role)
                print(role,'PASS',flush=True)
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise


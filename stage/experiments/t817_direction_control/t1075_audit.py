"""Single read-only mechanism check. All 'repairs' explicitly use future records."""
import fcntl,os,sys,time,traceback,shutil
from pathlib import Path
import numpy as np
import t1075_motion as diag
from t1074_develop import (s,t,read,write,_sha,_retired,base,guard,fixed,workers,D,E,R,
    OUT as PRIOR,AUTH as REG,PANELS,stats,confirm,ledger)
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1075_motion'
AUTH=s.pilot.AUTH=D/'T1075_MOTION_CHECK_AUTHORIZATION.json'
ROLES=['zero','verify','prefix','prefixqr','count','countqr','audit','close']
SRC=[HERE,E/'t1075_motion.py',E/'t1075_chain.sh',D/'T1075_MOTION_CHECK_PROTOCOL.md',REG,PRIOR/'LOCAL_READBACK.json']


def synthetic():
    rng=np.random.default_rng(1075)
    a=rng.normal(size=(2,32));b=rng.normal(size=(2,32))
    u=diag.replace(a,b,False);v=diag.replace(a,b,True)
    for k in diag.CASES:np.testing.assert_allclose(u[k],v[k],rtol=0,atol=1e-13)
    np.testing.assert_allclose(u['mean'].mean(0),a.mean(0),rtol=0,atol=1e-13)
    np.testing.assert_allclose(np.diff(u['difference'],axis=0),np.diff(a,axis=0),rtol=0,atol=1e-13)
    np.testing.assert_allclose(u['early']+u['late']+u['tail']-2*b,a,rtol=0,atol=1e-13)
    return dict(synthetic=True)


def prepare(dry):
    guard()
    assert not AUTH.exists() and not OUT.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(REG)=='42eb0861ed8939701755b6c9bd7b101ccac9d5af64a29109d61713fd496e8897'
    assert _sha(PRIOR/'LOCAL_READBACK.json')=='48001ec4e3f1581b303a30411e720d758e5584fbc1df3fdac0aaccaf1b057a88'
    t.check_receipt(PRIOR/'LOCAL_READBACK.json')
    a=read(REG);assert _retired(a['service_pid'],a['service_ticks'])
    assert not read(PRIOR/'audit/RESULT.json')['go_new_layout']
    for f in PRIOR.rglob('START.json'):
        a0=read(f);assert _retired(a0['pid'],a0['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    files=SRC+[PRIOR/k/'RESULT.json' for k in ('solve','solveqr','revisit','revisitqr','audit')]
    pins=dict(a['inputs'])
    for tag,(h,raw,source) in PANELS.items():
        r=h/'LOCAL_READBACK.json' if tag=='T1071' else raw/'ORIGINALS.json'
        assert pins[base.pin(r)]==_sha(r)
        t.check_receipt(r)
        orig={z['path']:z['sha256'] for z in read(r)['members']}
        for i in range(64):
            for path in ('physics.f64.z','trace.npz','DONE.json'):
                f=source(i,3)/path
                assert _sha(f)==orig[base.pin(f)]
                files.append(f)
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert synthetic()['synthetic']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),inputs=pins,start_ns=time.time_ns(),
        roles=ROLES,seconds=900,bytes_max=16*2**20,cpus=workers.topology(),forecast_variants=list(diag.CASES),
        future_labels=True,offline_only=True,actor_updates=0,optimizer_steps=0,physics=0,fit=0))
    OUT.mkdir()


def motion_worker(work,d,role,slot):
    cold=role=='prefixqr'
    old=read(PRIOR/('revisitqr' if cold else 'revisit')/'RESULT.json')
    result={}
    for tag,(h,raw,src) in PANELS.items():
        guard()
        p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        rows=[]
        for b in (slot,slot+16):
            guard();i=(b//2)*4+b%2
            rows.extend(diag.pair(i,src,p,old[tag]['rows'],cold))
        result[tag]=rows
    return dict(cpu=workers.topology()[slot],rows=result)


def recount(cold):
    dev=read(PRIOR/('solveqr' if cold else 'solve')/'RESULT.json')['rows']
    assert all(r['I']['calibrated'][1]==r['old']['calibrated'][1] for r in dev)
    cards=[read(D/f'T{n}_FACTOR_AUTHORIZATION.json')['cards'] for n in (1048,1051,1054)]
    report=diag.development(dev,cards,cold)
    fore=s.end('prefixqr' if cold else 'prefix')
    ref=read(PRIOR/'audit/RESULT.json')
    overall=ref['metrics']['all']['table']
    for k in ('old','S','B','I','J'):
        np.testing.assert_allclose([report['by']['all']['full'][k+suffix] for suffix in ('','_point')],
            [overall[k]['change'],overall[k]['absolute']],rtol=0,atol=1e-8)
    res={}
    for tag,(h,raw,src) in PANELS.items():
        guard()
        p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        rows=read(raw/'read/RESULT.json')
        count=stats.scalar if cold else stats.vector
        results={k:count(rows,[a|z[k] for a,z in zip(p,fore[tag],strict=True)]) for k in diag.CASES}
        confirm(results['I'],ref['retrospective'][tag]['I'])
        res[tag]=results
    return dict(dev=report,panels=res)


def execute(role,d):
    if role in ('zero','verify'):return synthetic()
    if role in ('prefix','prefixqr'):
        items=workers.supervise(OUT/role,d,role,HERE)
        assert [p['cpu'] for p in items]==workers.topology()
        rows={tag:sorted([v for w in items for v in w['rows'][tag]],key=lambda r:r['i']) for tag in PANELS}
        assert all([v['i'] for v in group]==list(range(64)) for group in rows.values())
        return rows
    if role in ('count','countqr'):return recount(role=='countqr')
    assert role=='audit'
    a=s.end('count');b=s.end('countqr')
    confirm(a,b);confirm(s.end('prefix'),s.end('prefixqr'))
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',ledger=logs,actor_updates=0,physics=0,fit=0,
                future_labels=True,training_authorized=False,cold_sha=_sha(OUT/'countqr/RESULT.json'),
                source_sha=_sha(PRIOR/'LOCAL_READBACK.json'),panels=b['panels'],summary=b['dev']['by']['all'])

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
        workers.worker(sys.argv[2],int(sys.argv[3]),motion_worker)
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



"""One-shot Stage service. Check retired original workers, pins and local receipts."""
from pathlib import Path
import fcntl,sys,time,traceback,shutil,os,math
import numpy as np
from t1082_paper import a,b,c,P,verify,scenes
from t1082_audit import R,E,D,read,write,s,t,ledger,confirm,workers,base,fixed,guard,_sha,_retired,_receipt,PANELS
from t1078_audit import MJB
HERE=Path(__file__).resolve()
import t1083_surface as model
OUT=s.pilot.OUT=R/'t1083_surface'
AUTH=s.pilot.AUTH=D/'T1083_SURFACE_AUTHORIZATION.json'
ROLES='zero verify prefix prefixqr count countqr audit close'.split()
SRC=[HERE,E/'t1083_chain.sh',E/'t1083_surface.py',E/'t1082_paper.py',E/'t948_sensor.py',E/'t947_range.py',
    D/'T1083_SURFACE_PROTOCOL.md',D/'T1079_DYNAMICS_RESULTS.md',P/'LOCAL_READBACK.json',MJB]
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(P/'LOCAL_READBACK.json')=='a8537a9a9a4d0af1f84de375e111175de009603587860302d7319b1b586fc2d8'
    t.check_receipt(P/'LOCAL_READBACK.json');assert verify()==read(P/'START_REPORT.json')['inputs']
    pins=dict(read(c.AUTH)['inputs'])
    files=SRC+[c.AUTH,c.OUT/'LOCAL_READBACK.json',c.OUT/'audit/RESULT.json',c.OUT/'prefix/RESULT.json',c.OUT/'prefixqr/RESULT.json']
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    import mujoco
    mj=mujoco.MjModel.from_binary_path(str(MJB))
    assert mj.geom(23).name=='chassis_collision' and np.allclose(mj.geom(23).size,model.HALF,atol=1e-12,rtol=0)
    assert np.all(mj.geom(23).pos==0.) and all(mj.geom(j).size[1]==.25 and mj.geom(j).pos[2]==.25 for j in (11,12))
    assert model.synthetic()['zero_tilt']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1200,bytes_max=48*2**20,cpus=workers.topology(),
        groups=['dev',*PANELS],cases=model.NAMES,originals=320,fits=0,
        physics=0,actor_updates=0,optimizer_steps=0,diagnostic_only=True))
    OUT.mkdir()
def group(tag,cold):
    if tag=='dev':
        orig=read(a.C/'audit/RESULT.json')['summary']['rows'] if cold else read(a.C/'estimate/RESULT.json')['rows']
        aligned=read(a.G/('devqr' if cold else 'dev')/'RESULT.json')
        data=read(a.OUT/('solveqr' if cold else 'solve')/'RESULT.json')['rows']
        return [v['d'] for v in aligned],[v['pose'][0] for v in orig],data
    p=scenes(PANELS[tag][0],tag,cold)
    data=read(a.OUT/('revisitqr' if cold else 'revisit')/'RESULT.json')[tag]['rows']
    return [v['alignment'] for v in p],[v['motion']['pose'][0] for v in p],data
def worker(work,d,role,slot):
    cold=role=='prefixqr'
    cards={k:read(D/f'T{k}_FACTOR_AUTHORIZATION.json')['cards'] for k in [1048,1051,1054,1071,1073]}
    out={}
    for tag in d['groups']:
        guard()
        aligned,pose,data=group(tag,cold);out[tag]=[]
        for i in range(slot,len(data),16):
            guard()
            key=1048+3*(i//64) if tag=='dev' else int(tag[1:])
            card=cards[key][f'L{i%64:02d}']
            assert data[i]['i']==i
            out[tag].append(model.example(a.source(tag,i),i,card,aligned[i],data[i]['Multi'],pose[i],cold))
    return dict(cpu=workers.topology()[slot],items=out)
def recount(cold):
    role='prefixqr' if cold else 'prefix'
    v=s.end(role);ref=read(c.OUT/role/'RESULT.json')
    out={}
    for tag,rows in v.items():
        guard()
        out[tag]=model.summary(rows,cold)
        if tag=='dev':
            for i in range(3):out[str(1048+3*i)]=model.summary(rows[64*i:64*(i+1)],cold)
            x=read(a.OUT/'audit/RESULT.json')['metrics']['all']['table']['Multi']['periods']['full']['err']
            assert abs(out[tag]['full']-x)<1e-9
        else:
            for z,w in zip(rows,ref[tag],strict=True):
                assert z['knots']==32 and z['i']==w['i']
                np.testing.assert_allclose(z['values'][0],w['observed']['future_mm'],rtol=0,atol=1e-9)
                np.testing.assert_allclose(z['values'][5],np.array(w['early']['variants']['XYH']['components'][2:4])*1000,rtol=0,atol=1e-8)
    return out
def execute(role,d):
    if role in ('zero','verify'):return model.synthetic()
    if role in ('prefix','prefixqr'):
        chunks=workers.supervise(OUT/role,d,role,HERE)
        assert [v['cpu'] for v in chunks]==workers.topology()
        out={}
        for tag in d['groups']:
            items=sorted([r for v in chunks for r in v['items'][tag]],key=lambda r:r['i'])
            assert [r['i'] for r in items]==list(range(192 if tag=='dev' else 64))
            out[tag]=items
        return out
    if role in ('count','countqr'):return recount(role=='countqr')
    assert role=='audit'
    first=s.end('count');other=s.end('countqr');confirm(first,other);confirm(s.end('prefix'),s.end('prefixqr'))
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',results=other,ledger=logs,actor_updates=0,optimizer_steps=0,physics=0,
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


"""One pass through immutable U files. Refuse to reuse a registration."""
import sys,os,time,shutil,fcntl,traceback
from pathlib import Path
import numpy as np
import t1078_wheel as diag
from t1077_audit import (trace,s,t,read,write,guard,fixed,workers,base,confirm,ledger,
    R,D,E,OUT as PRIOR,AUTH as REG,_sha,_retired,_receipt,PANELS)
from t1071_reader import ROOT
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1078_wheel'
AUTH=s.pilot.AUTH=D/'T1078_WHEEL_AUTHORIZATION.json'
MJB=ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/assets/phase10_original_scene.mjb'
ROLES=['zero','verify','prefix','prefixqr','count','countqr','audit','close']
SRC=[HERE,E/'t1078_wheel.py',E/'t1078_chain.sh',D/'T1078_WHEEL_PROTOCOL.md',E/'t1077_audit.py',
     D/'T1028_COUPLING_SOURCES.md',D/'T1029_MATCHED_RESULTS.md',MJB,REG,PRIOR/'LOCAL_READBACK.json',
     PRIOR/'prefix/RESULT.json',PRIOR/'prefixqr/RESULT.json',PRIOR/'audit/RESULT.json']
SHAS=['3c0326fd239393ee98ddc628dfe4c62610f0d828a6e98b7a9432f3f213e62519','8c6048048be086c65e97755f15748c6dda756235d92149d463a008ccadd05ed8','23c6f5dac8ac33b9c2a4b1d7be5defe8cfeb12b088c800d26244e1fb970e75ae','e7eadd417cff0c492ec4fccdca553151d209b7b576486c18fe3b6d67e4fcf1f4','0954cc628116ee759c92c19403969166082a8942e1ae9e54bbe7fcd561d21e5c']
def source(tag,i):
    return trace(i).parent if tag=='dev' else PANELS[tag][2](i,3)

def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(REG)=='5be2af8bf8b4db389c10d93a34528a4b3d11a9674023b37292e7a4ca598fc6a8'
    assert _receipt(PRIOR,REG,guard)['sha256']=='f273ebd91246faf0e5b94473e91b5a771734a7a9aaafa191eaa547bd217616c5'
    assert _sha(MJB)=='35a26b4d7c9071f541913216e3f6ca8d905e2b0d028d88c236457bce9637fdfe'
    reg=read(REG);assert _retired(reg['service_pid'],reg['service_ticks'])
    for f in PRIOR.rglob('START.json'):
        q=read(f);assert _retired(q['pid'],q['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    files=SRC.copy();pins=dict(reg['inputs'])
    for j,h in enumerate(('t1048_factor','t1051_factor','t1054_factor','t1071_cross','t1073_readonly')):
        receipt=R/h/('ORIGINALS.json' if j==4 else 'LOCAL_READBACK.json')
        assert _sha(receipt)==SHAS[j]
        files.append(receipt)
        orig={v['path']:v['sha256'] for v in read(receipt)['members']}
        for i in range(64):
            guard()
            root=source('dev',j*64+i) if j<3 else source(('T1071','T1073')[j-3],i)
            for name in ('trace.npz','control.npy','DONE.json','physics.f64.z','geometry.npy.z'):
                f=root/name
                k=base.pin(f)
                assert _sha(f)==orig[k]==pins.setdefault(k,orig[k])
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert diag.check_model(MJB)['steps']==0
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),inputs=pins,start_ns=time.time_ns(),
         roles=ROLES,seconds=900,bytes_max=32*2**20,cpus=workers.topology(),originals=320,
         actor_updates=0,optimizer_steps=0,physics=0,fit=0))
    OUT.mkdir()

def motion_worker(work,d,role,slot):
    cold=role=='prefixqr'
    guard()
    data=read(PRIOR/role/'RESULT.json')
    out={}
    for tag,rows in data.items():
        out[tag]=[]
        for j in range(slot,len(rows),16):
            guard()
            assert j==rows[j]['i']
            out[tag].append(diag.extract(source(tag,j),j,rows[j]['y'],cold))
    return dict(cpu=workers.topology()[slot],rows=out)

def recount(cold):
    rows=s.end('prefixqr' if cold else 'prefix')
    result={tag:diag.summary(group,cold) for tag,group in rows.items()}
    for j in range(3):
        part=rows['dev'][j*64:j*64+64]
        result['T'+str(1048+3*j)]=diag.summary(part,cold)
    return result

def execute(role,d):
    if role in ('zero','verify'):return diag.check_model(MJB)
    if role in ('prefix','prefixqr'):
        items=workers.supervise(OUT/role,d,role,HERE)
        assert [p['cpu'] for p in items]==workers.topology()
        rows={tag:sorted([v for w in items for v in w['rows'][tag]],key=lambda r:r['i']) for tag in ('dev',*PANELS)}
        for k,v in rows.items():assert [z['i'] for z in v]==list(range(192 if k=='dev' else 64))
        return rows
    if role in ('count','countqr'):return recount(role=='countqr')
    assert role=='audit'
    a=s.end('count');b=s.end('countqr')
    confirm(a,b);confirm(s.end('prefix'),s.end('prefixqr'))
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',ledger=logs,actor_updates=0,physics=0,fit=0,optimizer_steps=0,
                future_labels=True,training_authorized=False,cold_sha=_sha(OUT/'countqr/RESULT.json'),
                source_sha=_sha(PRIOR/'LOCAL_READBACK.json'),results=b)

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

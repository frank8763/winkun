"""T1077 one-time offline error decomposition with two independent record readers."""
import os,fcntl,time,sys,shutil,traceback
from pathlib import Path
import numpy as np
import t1077_accumulation as diag
from t1072_develop import trace
from t1076_develop import (s,t,read,write,guard,fixed,workers,base,confirm,ledger,stats,
    R,D,E,OUT as PRIOR,AUTH as REG,_sha,_retired,_receipt,PANELS)
HERE=Path(__file__).resolve()
OUT=s.pilot.OUT=R/'t1077_accumulation'
AUTH=s.pilot.AUTH=D/'T1077_ACCUMULATION_AUTHORIZATION.json'
OLD=R/'t1074_separate'
MOTION=R/'t1075_motion'
ROLES=['zero','verify','prefix','prefixqr','count','countqr','audit','close']
SRC=[HERE,E/'t1077_accumulation.py',E/'t1077_chain.sh',D/'T1077_ACCUMULATION_PROTOCOL.md',
     E/'t1076_develop.py',E/'t1076_model.py',E/'t1076_counts.py',REG,PRIOR/'LOCAL_READBACK.json',
     PRIOR/'audit/RESULT.json',MOTION/'LOCAL_READBACK.json']

def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(REG)=='cb98cebf5229e5c363d99f450ebdbbb19ea5473e311fd7cc7f6286e64778a035'
    assert _receipt(PRIOR,REG,guard)['sha256']=='8e99429606ab2147de5bcec83fe2d46e9fb64dafd474e3862963f24cf36012bd'
    assert _sha(MOTION/'LOCAL_READBACK.json')=='fb293ee47a1654a0a7cc095736b0a28a4c69821968104a52cd1e20c419781286'
    t.check_receipt(MOTION/'LOCAL_READBACK.json')
    reg=read(REG);assert _retired(reg['service_pid'],reg['service_ticks'])
    assert not read(PRIOR/'audit/RESULT.json')['go_new_layout']
    for f in PRIOR.rglob('START.json'):
        q=read(f);assert _retired(q['pid'],q['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    files=SRC+[PRIOR/k/'RESULT.json' for k in ('solve','solveqr','revisit','revisitqr')]
    files+=[MOTION/k/'RESULT.json' for k in ('prefix','prefixqr')]
    pins=dict(reg['inputs'])
    for f in files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    assert sum('/trace.npz' in f for f in pins)==320
    s.leases.verify_inputs(dict(inputs=pins))
    assert diag.synthetic()['increments']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),inputs=pins,
        start_ns=time.time_ns(),roles=ROLES,seconds=900,bytes_max=32*2**20,cpus=workers.topology(),
        cases=list(diag.CASES),retrospective_only=True,actor_updates=0,optimizer_steps=0,physics=0,fit=0))
    OUT.mkdir()

def motion_worker(work,d,role,slot):
    cold=role=='prefixqr';suffix='qr' if cold else ''
    guard()
    dev=read(PRIOR/('solve'+suffix)/'RESULT.json')['rows']
    result={'dev':[]}
    for i in range(slot,192,16):
        guard()
        r=dev[i];assert r['i']==i
        result['dev'].append(diag.example(i,trace(i),r['target'],r,r,None,cold))
    prev=read(OLD/('revisit'+suffix)/'RESULT.json')
    new=read(PRIOR/('revisit'+suffix)/'RESULT.json')
    ref=read(MOTION/role/'RESULT.json')
    for tag,(h,raw,src) in PANELS.items():
        guard()
        scene=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
        result[tag]=[]
        for i in range(slot,64,16):
            guard()
            a=scene[i] if tag=='T1071' else scene[i]|scene[i]['frozen']
            old=prev[tag]['rows'][i];r=new[tag]['rows'][i];y=ref[tag][i]
            assert old['i']==r['i']==y['i']==i
            result[tag].append(diag.example(i,src(i,3)/'trace.npz',y['target'],old,r,a,cold))
    return dict(cpu=workers.topology()[slot],rows=result)

def recount(cold):
    fore=s.end('prefixqr' if cold else 'prefix')
    ref=read(PRIOR/'audit/RESULT.json')
    result={}
    for tag,rows in fore.items():
        guard()
        rec=diag.calculations(rows,cold)
        if tag=='dev':
            for k in ('old','B','I','R','T','P'):
                for period in ('late','within'):
                    u=ref['metrics']['all']['table'][k]['periods'][period]
                    v=rec['results'][k]['motion'][period]
                    assert abs(u['err']-v['err'])<1e-9 and u['direction']==v['direction']
        else:
            h,raw,_=PANELS[tag]
            p=read(h/'cold_forecast/RESULT.json') if cold else read(h/'FORECAST.json')['rows']
            if tag=='T1073':p=[z|z['frozen'] for z in p]
            obs=read(raw/'read/RESULT.json')
            count=stats.scalar if cold else stats.vector
            rec['tables']={k:count(obs,[a|z['cases'][k] for a,z in zip(p,rows,strict=True)]) for k in diag.CASES}
            confirm(rec['tables']['P'],ref['retrospective'][tag]['P'])
        result[tag]=rec
    return result

def execute(role,d):
    if role in ('zero','verify'):return diag.synthetic()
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

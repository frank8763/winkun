"""One-shot Stage service. Check retired original workers, pins and local receipts."""
from pathlib import Path
import fcntl,sys,time,traceback,shutil,os,math
import numpy as np
from t1082_paper import a,b,c,P,verify,scenes
from t1082_audit import R,E,D,read,write,s,t,ledger,confirm,workers,base,fixed,guard,_sha,_retired,_receipt,PANELS
from t1078_audit import MJB
HERE=Path(__file__).resolve()
import json,io
import t1083_audit as original
import t1083_surface as model
from t990_confirm import _unpack
PRIOR=original.OUT
OUT=s.pilot.OUT=R/'t1083_readonly'
AUTH=s.pilot.AUTH=D/'T1083_READONLY_AUTHORIZATION.json'
ROLES='zero verify prefix count countqr audit close'.split()
SRC=[HERE,E/'t1083_readonly.sh',D/'T1083_READONLY_PROTOCOL.md',original.AUTH,*original.SRC]
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(original.AUTH)=='ca371f9403b9e97d63c0d4d5f914d135767475cfdb2051af37630264cc55f625'
    prior=read(original.AUTH);pins=dict(prior['inputs'])
    assert _retired(prior['service_pid'],prior['service_ticks'])
    starts=list(PRIOR.rglob('START.json'))
    for f in starts:
        q=read(f);assert _retired(q['pid'],q['ticks']) and q['auth']==_sha(original.AUTH)
    fault=read(PRIOR/'prefixqr/slot9/FAILED.json')
    assert '(shapes (17, 3), (18, 3) mismatch)' in fault['error'] and not list(PRIOR.glob('prefixqr/slot*/END.json'))
    assert len(starts)==36 and read(PRIOR/'prefix/END.json')['state']=='PASS'
    first=ledger(PRIOR/'prefix',read(PRIOR/'prefix/SAMPLING.json'))
    events=list(map(json.loads,(PRIOR/'prefixqr/ISOLATION.jsonl').read_text().splitlines()))
    assert not any(v['event']=='overlap' for v in events)
    for v in events:
        if v['event']=='spawn':assert _retired(v['pid'],v['ticks'])
    files=[f for f in PRIOR.rglob('*') if f.is_file()]
    for f in SRC+files:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=900,bytes_max=48*2**20,cpus=workers.topology(),
        originals=len(files),failed_service_starts=len(starts),first_ledger=first,groups=prior['groups'],
        fits=0,physics=0,actor_updates=0,optimizer_steps=0,diagnostic_only=True))
    OUT.mkdir()
    t.receipt([original.AUTH,*sorted(files),*original.SRC],OUT/'ORIGINALS.json')
def audit_one(tag,i,r,card,d,scene,row):
    path=a.source(tag,i);done=read(path/'DONE.json')
    n=min(done['steps']//100,50)
    native=np.frombuffer(_unpack(path,done,'physics.f64',136),'<f8').reshape(-1,17)
    g=np.load(io.BytesIO(_unpack(path,done,'geometry.npy',240)),allow_pickle=False)[1800:n*100+1]
    with np.load(path/'trace.npz',allow_pickle=False) as f:
        traj=f['poses']
        if len(traj)==n:
            assert done['steps']==100*n and (tag,i)==('dev',185)
            np.testing.assert_array_equal(f['last'],native[-1,:3])
            traj=np.vstack([traj,f['last']])
        p=traj[18:n+1]
    np.testing.assert_array_equal(p,native[1799:n*100:100,:3])
    np.testing.assert_array_equal(p[:,:2],g[::100,:2])
    rot=model.frame(g[:,3:7],True)
    h=np.arctan2(rot[:,1,0],rot[:,0,0])
    np.testing.assert_allclose(h,native[1799:n*100,2],rtol=0,atol=1e-10)
    ts=np.arange(1800,n*100+1)/500.
    people=np.zeros((len(ts),2,2))
    for j in range(2):
        turn,_,v=card['paths'][j][0];_,_,w=card['paths'][j][1]
        people[:,j]=card['org'][j]
        people[:,j,1]+=turn*v+(ts-turn)*w
    np.testing.assert_allclose(people,native[1799:n*100,7:11].reshape(-1,2,2),rtol=0,atol=1e-9)
    delta=people-g[:,None,:2];rad=np.array(card['radii'][:2])
    box=model.box(delta,g[:,3:7],g[:,2],rad,True)
    flat=model.planar(delta,h,rad,True)
    pose=np.column_stack([np.interp(ts,np.arange(18,n+1)/5.,col) for col in p.T])
    lin=model.planar(people-pose[:,None,:2],pose[:,2],rad,True)
    loc=((p[1:,0]-p[0,0])+1j*(p[1:,1]-p[0,1]))*np.exp(-1j*p[0,2])
    actual=np.c_[loc.real,loc.imag,p[1:,2]-p[0,2]]
    prediction=np.asarray(scene[:n-18]).copy();prediction[:,0]=row['Multi']['lon'][:n-18]
    values=[x.min(0)*1000 for x in [g[1:,20:22],box[1:],flat[1:],lin[1:],lin[10::10],
        model.projected(actual,d,True),model.projected(prediction,d,True)]]
    inc=(np.diff(prediction[:12,0],prepend=0)-np.diff(loc.real[:12],prepend=0))*1000
    observed=dict(i=i,knots=n-18,values=np.array(values).tolist(),
      times=[1801+int(np.argmin(col)) for col in g[1:,20:22].T],gap20=(g[10::10,20:22].min(0)*1000).tolist(),
      increment=inc.tolist(),whole=float(g[1:,20:22].min()*1000),
      surface_level=(1000*(flat[1:]-g[1:,20:22]).mean(0)).tolist(),
      nominal_delta=(np.diff(loc.real[:12],prepend=0)*1000-11.6).tolist())
    confirm(r,observed)
    return observed
def worker(work,d,role,slot):
    cards={k:read(D/f'T{k}_FACTOR_AUTHORIZATION.json')['cards'] for k in [1048,1051,1054,1071,1073]}
    result={};records=read(PRIOR/'prefix/RESULT.json')
    for tag,items in records.items():
        guard()
        aligned,pose,data=original.group(tag,True);result[tag]=[]
        for i in range(slot,len(items),16):
            guard()
            key=1048+3*(i//64) if tag=='dev' else int(tag[1:])
            result[tag].append(audit_one(tag,i,items[i],cards[key][f'L{i%64:02d}'],aligned[i],pose[i],data[i]))
    return dict(cpu=workers.topology()[slot],items=result)
def recount(cold):
    v=s.end('prefix') if cold else read(PRIOR/'prefix/RESULT.json')
    ref=read(c.OUT/('prefixqr' if cold else 'prefix')/'RESULT.json')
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
    if role=='prefix':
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
    first=s.end('count');other=s.end('countqr');confirm(first,other)
    t.check_receipt(OUT/'ORIGINALS.json')
    logs={'prefix':ledger(OUT/'prefix',read(OUT/'prefix/SAMPLING.json'))}
    return dict(state='AUDIT_PASS',results=other,ledger=logs,first_ledger=d['first_ledger'],
        original_failure=True,terminal_from_last=[185],actor_updates=0,optimizer_steps=0,physics=0,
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


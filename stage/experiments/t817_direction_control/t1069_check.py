"""One sealed geometric contrast, no retries or new simulation."""
import os,sys,time,traceback,fcntl,hashlib
from pathlib import Path
import numpy as np
import t1068_reader as ref
from t1068_reader import s,workers,R,E,D,ROOT,_sha,_retired,_receipt,_ledger,guard,read,write,t,base,fixed,IdleGPU
import t1069_align as fit
import t1067_motion as mo
import t1068_stats as stats
from t1035_risk import confirm
HERE=Path(__file__).resolve()
C=R/'t1067_pose';N=R/'t1068_cross'
OUT=s.pilot.OUT=R/'t1069_align'; AUTH=s.pilot.AUTH=D/'T1069_ALIGNMENT_AUTHORIZATION.json'
PROTO=D/'T1069_ALIGNMENT_PROTOCOL.md'
ROLES=['zero','verify','dev','devqr','calibrate','predict','predictqr','seal','matrix','scalar','audit','close']
FILES=[HERE,PROTO,E/'t1069_chain.sh',E/'t1069_align.py',E/'t1067_motion.py',E/'t1068_stats.py',E/'t1068_reader.py',E/'t1005_beams.py',E/'t1057_risk.py',E/'t988_workers.py',E/'t934_workers.py',E/'t913_pilot.py',E/'t917_learn.py',E/'t990_confirm.py',E/'t1006_readback.py',Path(s.leases.__file__),Path(fixed.base.resources.resource_isolation.__file__)]
def ep(i):
    if i>=192:return ref.loc(i-192,3)
    b,k=divmod(i%64,16)
    return R/f't{[1048,1051,1054][i//64]}_factor/sequence/slot{(k-b)%16}/{b}'
def prepare(dry):
    guard();assert not AUTH.exists() and not OUT.exists()
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(PROTO)=='ae549e1cff080469362bc9caf8c0de6b1e1ac6de169f797246afb0fe6dc36b91'
    files=FILES.copy();use=0
    for root,auth,digest in [(C,D/'T1067_POSE_AUTHORIZATION.json','82f0a16d155920c2b6babc6e5fe80b4e56680f8aa674c5690335a5b19d05e28d'),(N,ref.AUTH,'96e6b5c84cf8bf68ce12e0864733f004b45a1f5bf7844d16d42d862a47a48ad6')]:
        assert _sha(auth)==digest
        data=read(auth);assert _retired(data['service_pid'],data['service_ticks'])
        assert not list(root.rglob('FAIL*')) and (root/'LOCAL_READBACK.json').exists()
        meta=_receipt(root,auth,guard);use+=meta['bytes']
        files+=[auth,root/'LOCAL_READBACK.json',root/'audit/RESULT.json']
        for a in root.rglob('START.json'):
            y=read(a);assert _retired(y['pid'],y['ticks']) and read(a.parent/'END.json')['state']=='PASS'
    assert use+112*2**20<2**30
    assert _sha(C/'LOCAL_READBACK.json')=='373bbc01b549aacec413071b4ee98fea63ce47f697f60b9eab2d4123bde87dfe'
    assert _sha(N/'FORECAST.json')==read(N/'seal/RESULT.json')['sha']
    files.extend([C/'estimate/RESULT.json',C/'observations/RESULT.json',C/'labels/RESULT.json',C/'FROZEN.json',N/'FORECAST.json',N/'cold_forecast/RESULT.json',N/'read/RESULT.json',N/'recount/RESULT.json'])
    for i in range(288):
        guard();files.append(ep(i)/'trace.npz')
    pins={base.pin(x):_sha(x) for x in files}
    assert fit.synthetic()['ok']
    print('ready',use,len(pins),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(inputs=pins,service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),seconds=1800,bytes_max=32*2**20,
        roles=ROLES,cpus=workers.topology(),physics=0,fit=0,actor_updates=0,optimizer_steps=0,development=192,transfer=96,cutoff=.05,iterations=8,prior_bytes=use))
    OUT.mkdir()
def unit(work,spec,role,slot):
    cold=role.endswith('qr');dev=role.startswith('dev')
    if dev:
        data=read(C/'audit/RESULT.json')['summary']['rows'] if cold else read(C/'estimate/RESULT.json')['rows']
    else:
        data=read(N/'cold_forecast/RESULT.json') if cold else read(N/'FORECAST.json')['rows']
        q=s.end('calibrate')['qr' if cold else 'main']
        assert not (OUT/'seal').exists()
    rows=[]
    for i in range(slot,len(data),16):
        guard();p=ep(i if dev else i+192)/'trace.npz';v=data[i];assert v['i']==i
        assert _sha(p)==spec['inputs'][base.pin(p)]
        with np.load(p,allow_pickle=False) as src:x=src['states'][:19]
        if not dev:assert hashlib.sha256(x.tobytes()).hexdigest()==v['obs19']
        desc=fit.align(x,cold);r=dict(i=i,d=desc)
        if desc is not None:
            a=v if dev else v['motion'];r['scale']=a['scale']
            for tag,m in [('motion',mo.interp(np.array(a['pose']),cold)),('straight',mo.nominal(mo.DT))]:
                vals=mo.gaps(desc,m,cold)
                r[tag]=dict(value=vals)
                if not dev:
                    z=mo.decide(dict(value=vals,scale=a['scale']),v['reference'],q[tag])
                    r[tag].update(z)
        rows.append(r)
    return dict(rows=rows,cpu=workers.topology()[slot])
def calibration(cold):
    tab=read(C/('labels' if cold else 'observations')/'RESULT.json')
    dev=s.end('devqr' if cold else 'dev')
    out={}
    for k in ['motion','straight']:
        if cold:
            out[k]=[max([0.]+[(x[k]['value'][j]-.05)/x['scale'] for x,y in zip(dev,tab,strict=True) if x['d'] and y['future'][j]<.05]) for j in range(4)]
        else:
            a=np.array([[*x[k]['value'],x['scale'],*y['future']] for x,y in zip(dev,tab,strict=True) if x['d']])
            out[k]=np.where(a[:,5:]<.05,(a[:,:4]-.05)/a[:,4,None],0).max(0).clip(0).tolist()
    return out
def assess(cold,gpu=None):
    assert _sha(OUT/'FORECAST.json')==s.end('seal')['sha']
    assert (OUT/'seal/END.json').stat().st_mtime_ns<(OUT/'matrix/START.json').stat().st_mtime_ns
    a=read(N/'read/RESULT.json')
    z=s.end('predictqr') if cold else read(OUT/'FORECAST.json')['rows']
    orig=read(N/'cold_forecast/RESULT.json') if cold else read(N/'FORECAST.json')['rows']
    out={}
    for tag in ('straight','motion'):
        p=[]
        for d,v in zip(z,orig,strict=True):
            if d['d'] is None:
                no=[False,False]
                p.append(dict(joint=None,old=None,components=None,adaptive=no,geo=no,allow=no,point=no,calibrated=no,prior_point=no))
            else:p.append(dict(v,**d[tag]))
        y=stats.scalar(a,p) if cold else stats.vector(a,p,gpu)
        out[tag]=dict(stats=y,gates=stats.gates(y))
    return out
def main(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    spec=read(AUTH)
    assert time.time_ns()-spec['start_ns']<1800e9 and spec['roles']==ROLES
    assert int(os.environ['STAGE_SERVICE_PID'])==spec['service_pid'] and not _retired(spec['service_pid'],spec['service_ticks'])
    s.leases.verify_inputs(spec)
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert s.end('audit')['state']=='AUDIT_PASS'
        files=[AUTH,*FILES,*sorted(x for x in OUT.rglob('*') if x.is_file())]
        assert sum(x.stat().st_size for x in files)<31*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');return
    def run():
        if role in ['zero','verify']:return fit.synthetic()
        if role in ('dev','devqr','predict','predictqr'):
            pieces=workers.supervise(OUT/role,spec,role,HERE)
            assert [r['cpu'] for r in pieces]==workers.topology()
            rows=sorted([r for p in pieces for r in p['rows']],key=lambda r:r['i'])
            assert [r['i'] for r in rows]==list(range(192 if role.startswith('dev') else 96))
            return rows
        if role=='calibrate':
            confirm(s.end('dev'),s.end('devqr'))
            a=calibration(False);b=calibration(True);confirm(a,b)
            return dict(main=a,qr=b,missing=[r['i'] for r in s.end('dev') if r['d'] is None])
        if role=='seal':
            assert not any((OUT/k).exists() for k in ('matrix','scalar','audit'))
            u=s.end('predict');v=s.end('predictqr');confirm(u,v)
            for a,b in zip(u,v,strict=True):
                if a['d'] is None:continue
                for name in ('motion','straight'):
                    for k in ('point','calibrated'):assert a[name][k]==b[name][k]
            write(OUT/'FORECAST.json',dict(rows=u,cold_sha=_sha(OUT/'predictqr/RESULT.json'),q=s.end('calibrate')))
            return dict(sha=_sha(OUT/'FORECAST.json'),n=len(u))
        if role=='matrix':
            with (R.parent/'.stage_gpu.lock').open('rb') as lk:
                try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:return dict(results=assess(False),gpu=dict(enabled=False,reason='busy'))
                gpu=IdleGPU()
                return dict(results=assess(False,gpu),gpu=gpu.meta)
        if role=='scalar':return assess(True)
        a=s.end('matrix');b=s.end('scalar');confirm(a['results'],b)
        ledger={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('dev','devqr','predict','predictqr')}
        return dict(state='AUDIT_PASS',results=b,ledger=ledger,gpu=a['gpu'],physics=0,actor_updates=0,fit=0,optimizer_steps=0)
    s.l.record(OUT/role,run)
if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare']+ROLES and not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:main(role);print(role,'PASS',flush=True)
            except BaseException:
                if OUT.exists():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

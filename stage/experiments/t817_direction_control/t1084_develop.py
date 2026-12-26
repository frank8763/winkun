"""One-shot Stage service. Check retired original workers, pins and local receipts."""
from pathlib import Path
import fcntl,sys,time,traceback,shutil,os,math
import numpy as np
from t1082_paper import a,b,c,P,verify,scenes
from t1082_audit import R,E,D,read,write,s,t,ledger,confirm,workers,base,fixed,guard,_sha,_retired,_receipt,PANELS
from t1078_audit import MJB
HERE=Path(__file__).resolve()
from unittest.mock import patch
import t1083_readonly as prev
import t1083_audit as initial
import t1084_clearance as geo
import t1085_transition as dyn
import t1076_counts as counts
from t1079_develop import stats,IdleGPU
OUT=s.pilot.OUT=R/'t1084_joint'
AUTH=s.pilot.AUTH=D/'T1084_JOINT_AUTHORIZATION.json'
ROLES='zero verify prefix prefixqr surface surfaceqr solve solveqr freeze revisit revisitqr audit close'.split()
SRC=[HERE,E/'t1084_chain.sh',E/'t1084_clearance.py',E/'t1085_transition.py',D/'T1084_JOINT_PROTOCOL.md',
     prev.AUTH,prev.OUT/'LOCAL_READBACK.json',prev.OUT/'ORIGINALS.json',prev.OUT/'prefix/RESULT.json',
     prev.OUT/'audit/RESULT.json',prev.HERE,initial.HERE,E/'t1076_counts.py',E/'t1079_dynamics.py',
     E/'t1079_develop.py',E/'t1074_model.py',E/'t1083_surface.py',E/'t1084_device.py']
NEW=(*geo.GEOM,*dyn.KEYS)
NAMES=('old','B','I','Direct','Multi',*NEW)
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(prev.AUTH)=='34ed07ac4c64200ac860e57eb44b0fdd122e9aeda02f197977a323b6d535ed53'
    assert _receipt(prev.OUT,prev.AUTH,guard)['sha256']=='ea04953bdf55cb6f32dfc91b002f57f8762e419dea507cd5993c212983f5ceb5'
    t.check_receipt(prev.OUT/'ORIGINALS.json')
    u=read(prev.AUTH);assert _retired(u['service_pid'],u['service_ticks'])
    for f in prev.OUT.rglob('START.json'):
        q=read(f);assert _retired(q['pid'],q['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    assert read(prev.OUT/'audit/RESULT.json')['state']=='AUDIT_PASS'
    pins=dict(u['inputs'])
    for f in SRC:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert dyn.synthetic()['convolution'] and geo.synthetic()['edge']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1800,bytes_max=128*2**20,cpus=workers.topology(),
        groups=['dev',*PANELS],cases=list(NEW),main='Roll',fits_per_path=20,train_only_calibrations=4,
        knots=12,step_s=.2,grid_s=.002,ridge=.01,threshold_m=.05,physics=0,actor_updates=0,optimizer_steps=0))
    OUT.mkdir()
def records(cold):
    return read((prev.OUT if cold else initial.OUT)/'prefix/RESULT.json')['dev']
def worker(work,d,role,slot):
    cold=role=='prefixqr';prior=read(a.OUT/role/'RESULT.json')
    aligned=read(a.G/('devqr' if cold else 'dev')/'RESULT.json')
    rows=[]
    for i in range(slot,192,16):
        guard()
        x=a.feature('dev',i,cold,dict(i=i,x=prior[i]['x'][:29]))
        np.testing.assert_allclose(x,prior[i]['x'],rtol=0,atol=1e-8)
        v=dyn.features(x,aligned[i]['d'],cold)
        rows.append(dict(i=i,x=v.tolist()))
    return dict(cpu=workers.topology()[slot],items=rows)
def surface(cold):
    raw=records(cold)
    align,poses,prior=initial.group('dev',cold)
    folds=[];rows=[]
    for tr,te in a.splits():
        cal=geo.calibrate(raw,tr,cold)
        folds.append(dict(train=tr.tolist(),cal=cal))
        for j in te:
            guard();i=int(j);m=prior[i]['Multi']
            variants=geo.score(np.array(m['lon']),poses[i],align[i],m,cal,cold,True)
            assert all(w['adjusted'][0]<=m['adjusted'][0]+1e-10 for w in variants.values())
            rows.append(dict(i=i,**variants))
    return dict(rows=rows,folds=folds)

def summarize(rows,cold):
    with patch.object(counts,'NAMES',NAMES):return counts.metrics(rows,cold)
def gates(m,steps,aux):
    g=counts.gates({k:v|dict(table=v['table']|{'P':v['table']['Roll']}) for k,v in m.items()})
    z=m['all']['table'];p=z['Roll']['periods']
    for key in ['Direct','Multi','Flat','Step','Body']:
        q=z[key]['periods']
        g['beats_'+key]=p['full']['err']<q['full']['err'] and p['within']['err']<q['within']['err']
    g.update(response_direction=p['late']['direction']>z['old']['periods']['late']['direction'],
        within_direction=p['within']['direction']>z['Multi']['periods']['within']['direction'],
        increment=steps['Roll']['step']['response']<steps['Multi']['step']['response'],
        end=steps['Roll']['end']['response']<steps['Multi']['end']['response'],
        late_D=aux['Roll']['D']['late']['response']<aux['Roll']['D']['late']['zero'],
        late_W=aux['Roll']['W']['late']['response']<aux['Roll']['W']['late']['zero'],
        D_point=aux['Roll']['D']['step']['point']<aux['Mean']['D']['step']['point'])
    return g

def incremental(rows,cold):
    y=np.asarray([r['target'] for r in rows])*1000
    def dk(x):return a.model.delta(x,cold)
    def periods(x):
        return dict(step=np.diff(x,axis=1,prepend=0.),end=x[:,-1],net=x[:,-1]-x[:,5])
    q=periods(dk(y));out={}
    for k in ('old','Direct','Multi',*dyn.KEYS):
        t=periods(dk(1000*np.asarray([r[k]['lon'][:12] for r in rows])))
        out[k]={}
        for name,v in t.items():
            z=q[name];e=v-z
            good=(abs(v)>1e-6)&(abs(z)>1e-6)&(v*z>0)
            rms=lambda x:math.sqrt(math.fsum(float(j*j) for j in x.ravel())/x.size) if cold else float(np.sqrt(np.mean(x*x)))
            out[k][name]=dict(response=rms(e),zero=rms(z),amp=rms(v),hit=int(good.sum()),total=int(v.size),ties=int((abs(v)<=1e-6).sum()))
    return out

def apply_motion(i,h,p,m,cal,cold):
    lon=np.asarray(m['lon']).copy()
    z=h.cumsum(0)[:,0]/1000.
    lon[12:]+=z[-1]-lon[11];lon[:12]=z
    return geo.score(lon,p[0],p[1],m,cal,cold)['Bound']
def dynamics(cold):
    x=np.array([r['x'] for r in s.end('prefixqr' if cold else 'prefix')])
    y=a.labels('dev',cold);target=y[:,:,[0,1,3]]
    raw=records(cold)
    np.testing.assert_allclose(target[:,:,0]-11.6,[v['nominal_delta'] for v in raw],rtol=0,atol=1e-8)
    initial_fit=s.end('surfaceqr' if cold else 'surface')
    align,poses,prior=initial.group('dev',cold)
    rows=[];folds=[];pred={k:[] for k in (*dyn.KEYS,'Mean')}
    for b,(tr,te) in enumerate(a.splits()):
        guard()
        cf=initial_fit['folds'][b];assert cf['train']==tr.tolist()
        model=dyn.fit(x[tr],target[tr],cold)
        folds.append(dict(train=tr.tolist(),model=model,cal=cf['cal']))
        if not len(te):continue
        v=dyn.predict(x[te],model,cold)
        v['Mean']=np.broadcast_to(np.array(model['my']),target[te].shape)
        for k,u in v.items():pred[k].extend(u.tolist())
        for j,it in enumerate(te):
            guard();i=int(it);r=prior[i]
            add={k:apply_motion(i,v[k][j],(poses[i],align[i]),r['Multi'],cf['cal'],cold) for k in dyn.KEYS}
            starter=initial_fit['rows'][i]
            assert starter['i']==r['i']==i
            rows.append({k:r[k] for k in ('truth','target','front','old','B','I','Multi','Direct')}|starter|add)
    met=summarize(rows,cold)
    steps=incremental(rows,cold)
    def convert(z):
        arr=np.asarray(z);q,r,c=arr.transpose(2,0,1)
        return np.stack([q,r,r-c,c,q-r],axis=2)
    aux=a.model.score(y,{k:convert(z) for k,z in pred.items() if k!='Body'},cold)
    return dict(folds=folds,metrics=met,steps=steps,aux=aux,gates=gates(met,steps,aux),rows=rows,pred=pred)
def historical(cold):
    check=read(OUT/'FROZEN.json')['qr' if cold else 'main']
    result={}
    for tag,(h,raw,src) in PANELS.items():
        guard()
        align,poses,prior=initial.group(tag,cold)
        p=scenes(h,tag,cold);ref=read(raw/'read/RESULT.json')
        x=np.array([dyn.features(a.feature(tag,i,cold,dict(i=i,x=r['x'][:29])),align[i],cold) for i,r in enumerate(prior)])
        v=dyn.predict(x,check['model'],cold);cal=check['cal']
        rows=[]
        for i,r in enumerate(prior):
            guard();m=r['Multi']
            assert m['adjusted'][1]==p[i]['adjusted'][1]
            extra=geo.score(np.array(m['lon']),poses[i],align[i],m,cal,cold,True)
            extra.update({k:apply_motion(i,v[k][i],(poses[i],align[i]),m,cal,cold) for k in dyn.KEYS})
            rows.append(dict(i=i,**extra))
        fn=stats.scalar if cold else stats.vector
        table={k:fn(ref,[scene|r[k] for scene,r in zip(p,rows,strict=True)]) for k in NEW}
        assert all(not z['missing'] for z in table.values())
        result[tag]=dict(rows=rows,tables=table,pred={k:q.tolist() for k,q in v.items()},x=x.tolist())
    return result
def execute(role,d):
    if role in ('zero','verify'):return dict(**dyn.synthetic(),**geo.synthetic())
    if role in ('prefix','prefixqr'):
        chunks=workers.supervise(OUT/role,d,role,HERE)
        assert [v['cpu'] for v in chunks]==workers.topology()
        items=sorted([r for v in chunks for r in v['items']],key=lambda r:r['i'])
        assert [r['i'] for r in items]==list(range(192))
        return items
    if role in ('surface','surfaceqr'):return surface(role=='surfaceqr')
    if role in ('solve','solveqr'):return dynamics(role=='solveqr')
    if role=='freeze':
        main=s.end('solve');qr=s.end('solveqr')
        confirm(s.end('prefix'),s.end('prefixqr'));confirm(s.end('surface'),s.end('surfaceqr'));confirm(main,qr)
        frozen={k:v['folds'][3] for k,v in [('main',main),('qr',qr)]}
        write(OUT/'FROZEN.json',frozen)
        from t1084_device import verify_gpu
        gpu=verify_gpu(main,s.end('prefix'),initial.group('dev',False),a.labels('dev',False),guard,R,IdleGPU)
        return dict(sha=_sha(OUT/'FROZEN.json'),gpu=gpu,gates=main['gates'])
    assert _sha(OUT/'FROZEN.json')==s.end('freeze')['sha']
    if role in ('revisit','revisitqr'):return historical(role=='revisitqr')
    assert role=='audit'
    left=s.end('revisit');right=s.end('revisitqr');confirm(left,right)
    dev=s.end('solveqr')
    met=summarize(dev['rows'],True);dec=gates(met,incremental(dev['rows'],True),dev['aux'])
    assert dec==s.end('freeze')['gates']
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',metrics=met,steps=dev['steps'],aux=dev['aux'],gates=dec,
             go_new_layout=all(dec.values()),retrospective={k:w['tables'] for k,w in right.items()},
             frozen=s.end('freeze'),ledger=logs,actor_updates=0,optimizer_steps=0,physics=0,solves_per_path=20)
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


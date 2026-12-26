"""Cross-root kinematic diagnostics using only signed continuous-training fragments."""
from pathlib import Path
import sys, os, math, shutil, fcntl, time, json, traceback
import numpy as np
import t905_panel as t
from t905_panel import core, base, fixed, leases, read, write
HERE=Path(__file__).resolve()
DOC=base.DOC
PROTO=DOC/'T909_MOTION_PROTOCOL.md'
AUTH=DOC/'T909_MOTION_AUTHORIZATION.json'
OUT=fixed.RUNS/'t909_motion'
ROOTS=('long_left','long_right','north','south')
GEOM=DOC.parent/'memory_weighted_fork/front_steering_geometry_contract/FINDINGS.md'
ST=time.monotonic()
waited=0.
def guard(cpu):
    global waited
    assert os.sched_getaffinity(0)=={cpu}
    while cpu not in leases.resource_sample()[0]:
        assert waited<60
        time.sleep(.25)
        waited+=.25
    assert time.monotonic()-ST<180 and shutil.disk_usage(fixed.ROOT).free>40*2**30

def provenance():
    files=[HERE,PROTO,GEOM,core.DESIGN,core.ENTRY,core.trial.DESIGN,core.rr.ENTRY,Path(t.__file__),Path(leases.__file__),Path(fixed.__file__)]
    design=read(core.trial.DESIGN)
    cal=read(core.DESIGN)['identity']['calibration']
    assert '0.125000001' in GEOM.read_text()
    for folder in (*core.SOURCES,core.rr.COLD_RUN):
        index=folder/'LOCAL_READBACK.json'
        base.window.small.checked_members(index)
        files += [index,folder/'PROGRESS.json']
        p=read(folder/'PROGRESS.json')
        expected='INCOMPLETE' if folder==core.SOURCES[0] else 'COMPLETE'
        assert p['state']==expected
        for pid,ts in [(p['supervisor'],p['startticks'])]+[(w['pid'],w['startticks']) for w in p['workers'].values()]:
            assert fixed.base.service.startticks(pid)!=ts
    rows=[]
    for batch,folder in enumerate(core.SOURCES,1):
        audit=(core.rr.COLD_RUN if batch==1 else folder)/'AUDIT.json'
        files.append(audit)
        a=read(audit)
        assert a['state']=='AUDIT_PASS' and not a['audit_physics']
        if batch==1:assert a['source']==folder.name and a['archived_steps']==207532 and a['physics']==0
        else:assert a['physics']==207532
        for i,root in enumerate(ROOTS):
            att=folder/f'ATTEMPT_{i:02d}.json'
            ready=folder/f'READY_{8+i}.json'
            done=folder/f'DONE_{i:02d}.json'
            ledger=folder/f'STEPS_{i:02d}.u8'
            files.extend([att,ready,done,ledger])
            j=read(att)['spec']
            assert j==design['blocks'][folder.name][i] and (j['arm'],j['task'],j['batch'])==('continuous',root,batch)
            reset=read(ready)['resets'][str(i)]
            assert reset==design['roots'][root]['reset'] and not reset['native_steps']
            assert ledger.read_bytes()==b'\1'*j['limit']
            assert read(done)['steps']==j['limit']==sum(e['steps'] for e in read(done)['episodes'])
            for idx,ep in enumerate(read(done)['episodes']):
                record,=[r for r in a['rows'] if r['slot']==i and r['episode']==idx]
                assert (record['task'],record['steps'])==(root,ep['steps'])
                f=folder/f'roll_{i}/ep_{idx:02d}/trace.npz'
                phys=f.with_name('physics.f64')
                assert fixed.sha(f)==ep['trace'] and fixed.sha(phys)==ep['physics']
                files.extend([f,phys])
                rows.append(dict(root=root,batch=batch,episode=idx,steps=ep['steps'],trace=base.pin(f),pose=reset['actual_execution_pose']))
    assert len(rows)==16 and sum(r['steps'] for r in rows)==415064
    assert [r['trace'] for r in rows]==cal['paths']
    pins={base.pin(f):fixed.sha(f) for f in files}
    old=read(core.DESIGN)['inputs']
    for f in files:
        if f.is_relative_to(base.BASE) and f.name in ('trace.npz','physics.f64'):
            assert old[base.pin(f)]==pins[base.pin(f)]
    return dict(inputs=pins,rows=rows,roles=dict(main=14,cold=15),max_seconds=180,max_bytes=8*2**20,physics=0,optimizer=0)

def percentile(values,cold):
    if not len(values):return None
    x=sorted(float(y) for y in values)
    def q(u):
        if not cold:return float(np.quantile(x,u))
        r=(len(x)-1)*u
        i=int(r)
        return x[i]+(x[math.ceil(r)]-x[i])*(r-i)
    return dict(n=len(x),minimum=x[0],median=q(.5),p95=q(.95),maximum=x[-1])

def fit(data,cold):
    a,b,v,w=data.T
    if cold:
        m=math.fsum(a)/len(a)
        n=math.fsum(v)/len(v)
        slope=math.fsum((s-m)*(u-n) for s,u in zip(a,v))/math.fsum((s-m)**2 for s in a)
        offset=n-slope*m
        gain=math.fsum(s*y for s,y in zip(b,w))/math.fsum(s*s for s in b)
    else:
        slope,offset=np.linalg.lstsq(np.column_stack([a,np.ones(len(a))]),v,rcond=None)[0]
        gain=np.linalg.lstsq(b[:,None],w,rcond=None)[0][0]
    return dict(slope=float(slope),intercept=float(offset),gain=float(gain),count=len(a))

def predict(actions,coef,cold):
    x=y=theta=0.
    for drive,steer in actions:
        s=max(0.,float(drive)*coef['slope']+coef['intercept'])*.2
        k=float(steer)*coef['gain']
        angle=k*s
        if cold:
            # Exact circular-arc integral, with the straight-line limit.
            if abs(angle)<1e-7:
                x+=s*(math.cos(theta)-angle*math.sin(theta)/2)
                y+=s*(math.sin(theta)+angle*math.cos(theta)/2)
            else:
                x+=(math.sin(theta+angle)-math.sin(theta))/k
                y+=(math.cos(theta)-math.cos(theta+angle))/k
        else:
            chord=s*np.sinc(angle/(2*np.pi))
            x+=chord*np.cos(theta+angle/2)
            y+=chord*np.sin(theta+angle/2)
        theta+=angle
    return [float(x),float(y),float(theta)]

def solve(cold,cpu):
    cfg=read(AUTH)
    leases.verify_inputs(cfg)
    ref=read(core.DESIGN)['identity']['calibration']
    samples={k:[] for k in ROOTS}
    fragments=[]
    negative=0
    for r in cfg['rows']:
        guard(cpu)
        p=fixed.ROOT/r['trace']
        with np.load(p) as z:
            actions=z['actions'].astype(float)
            counts=z['counts']
            a=np.vstack([z['poses'],z['last_pose']])
        native=np.fromfile(p.with_name('physics.f64'),dtype='<f8').reshape(-1,9)[:,:3]
        assert len(native)==r['steps']==counts.sum() and len(counts)==len(actions)
        assert (counts[:-1]==100).all() and 1<=counts[-1]<=100
        assert np.isfinite(native).all() and np.isfinite(actions).all()
        start=np.asarray(r['pose'])
        pts=np.vstack([start,native[counts.cumsum()-1]])
        assert np.array_equal(a,pts)
        if cold:
            data=[]
            for j,(u,v) in enumerate(zip(pts,pts[1:])):
                dist=math.dist(u[:2],v[:2])
                if counts[j]!=100 or dist<.0006:continue
                yaw=math.remainder(v[2]-u[2],2*math.pi)
                data.append([*actions[j],dist/.2,yaw/dist])
                negative+=int((v[0]-u[0])*math.cos(u[2])+(v[1]-u[1])*math.sin(u[2])<0)
            data=np.array(data).reshape(-1,4)
            delay=[next((j*.002 for j,v in enumerate(native,1) if math.dist(v[:2],start[:2])>=d),None) for d in (.0006,.01)]
        else:
            diff=np.diff(a,axis=0)
            ds=np.linalg.norm(diff[:,:2],axis=1)
            ok=(counts==100)&(ds>=.0006)
            yaw=np.arctan2(np.sin(diff[:,2]),np.cos(diff[:,2]))
            data=np.column_stack([actions[ok],ds[ok]/.2,yaw[ok]/ds[ok]])
            negative+=int(((diff[:,0]*np.cos(a[:-1,2])+diff[:,1]*np.sin(a[:-1,2]))[ok]<0).sum())
            ds0=np.linalg.norm(native[:,:2]-start[:2],axis=1)
            delay=[float((idx[0]+1)*.002) if len(idx:=np.flatnonzero(ds0>=d)) else None for d in (.0006,.01)]
        samples[r['root']].append(data)
        fragments.append((r,pts if cold else a,actions,delay,len(data)))
    full=np.vstack([s for v in samples.values() for s in v])
    overall=fit(full,cold)
    for key,v in overall.items():assert abs(ref[key]-v)<1e-10
    def stats(x):return percentile(x,cold)
    output=dict(all_fit=overall,archived_steps=415064,new_steps=0,optimizer=0,negative_projections=negative,
                speed=stats(full[:,2]),curvature=stats(np.abs(full[:,3])),large_steer=int((np.abs(full[:,1])>=.9).sum()),
                roots={},episodes=[],horizons={})
    for root in ROOTS:
        guard(cpu)
        f=fit(np.vstack([s for k,v in samples.items() if k!=root for s in v]),cold)
        a,b,v,w=np.vstack(samples[root]).T
        output['roots'][root]=dict(fit=f,speed_abs_error=stats(abs(v-f['slope']*a-f['intercept'])),
           curvature_abs_error=stats(abs(w-f['gain']*b)),large_steer=int((np.abs(b)>=.9).sum()))
    for r,a,acts,delay,count in fragments:
        root=r['root']
        times={}
        for horizon in (1,3,5):
            j=horizon*5
            if r['steps']<100*j:continue
            dx,dy,dh=a[j]-a[0]
            h=a[0,2]
            if cold:
                v=complex(dx,dy)*complex(math.cos(h),-math.sin(h))
                x,y=v.real,v.imag
            else:
                x,y=np.array([[np.cos(h),np.sin(h)],[-np.sin(h),np.cos(h)]])@np.array([dx,dy])
            actual=[float(x),float(y),math.remainder(dh,2*math.pi)]
            pred=predict(acts[:j],output['roots'][root]['fit'],cold)
            times[str(horizon)]=dict(actual=actual,predicted=pred,abs_y_error=abs(float(y)-pred[1]),xy_error=math.dist(actual[:2],pred[:2]))
        strong=bool('3' in times and ((acts[:15,1]>=.9).all() or (acts[:15,1]<=-.9).all()))
        output['episodes'].append(dict(root=root,batch=r['batch'],episode=r['episode'],valid=count,delay=delay,times=times,strong=strong))
    eps=output['episodes']
    output['delay']=[stats([r['delay'][k] for r in eps if r['delay'][k] is not None]) for k in range(2)]
    for h in ('1','3','5'):
        items=[r['times'][h] for r in eps if h in r['times']]
        output['horizons'][h]=dict(covered=len(items),abs_lateral=stats([abs(v['actual'][1]) for v in items]),
                   abs_y_error=stats([v['abs_y_error'] for v in items]),xy_error=stats([v['xy_error'] for v in items]))
    for root,details in output['roots'].items():
        items=[r for r in eps if r['root']==root and '3' in r['times']]
        details.update(three_second_y_error=stats([v['times']['3']['abs_y_error'] for v in items]),strong=sum(x['strong'] for x in items))
    covered=sum(bool(x['strong']) for x in output['roots'].values())
    output['strong_roots']=covered
    output['qualified']=covered>=2 and all(v['three_second_y_error'] and v['three_second_y_error']['p95']<=.125000001 for v in output['roots'].values())
    return output

def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare(x[k],y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):compare(a,b)
    elif isinstance(x,float):assert abs(x-y)<=1.e-8,(x,y)
    else:assert x==y

def main():
    role=sys.argv[1]
    cpu={'prepare':14,'main':14,'cold':15,'close':14}[role]
    guard(cpu)
    if role=='prepare':
        assert not AUTH.exists() and not OUT.exists()
        cfg=provenance()
        guard(cpu)
        write(AUTH,cfg)
        OUT.mkdir()
        print('locked',len(cfg['inputs']))
        return
    assert OUT.exists()
    if role=='close':
        for key in ('main','cold'):
            rec=read(OUT/(key+'_START.json'))
            assert fixed.base.service.startticks(rec['pid'])!=rec['startticks']
            assert read(OUT/(key+'_END.json'))['state']=='PASS'
        compare(read(OUT/'main.json'),read(OUT/'cold.json'))
        leases.verify_inputs(read(AUTH))
        t.receipt([AUTH,HERE,PROTO,*sorted(OUT.glob('*.json'))],OUT/'LOCAL_READBACK.json')
        return
    write(OUT/(role+'_START.json'),dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),cpu=cpu,authorization=fixed.sha(AUTH)))
    try:
        result=solve(role=='cold',cpu)
        write(OUT/(role+'.json'),result)
        if role=='cold':compare(read(OUT/'main.json'),result)
        guard(cpu)
        write(OUT/(role+'_END.json'),dict(state='PASS',elapsed=time.monotonic()-ST,paused=waited,physics=0))
        print(role,result['qualified'],result['strong_roots'])
    except BaseException:
        write(OUT/(role+'_FAIL.json'),dict(error=traceback.format_exc(),physics=0))
        raise
    assert sum(p.stat().st_size for p in OUT.iterdir())<8*2**20

if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

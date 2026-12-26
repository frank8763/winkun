"""Constant-curvature chord inverse on the development observations only."""
import math,os,fcntl,traceback,shutil
from pathlib import Path
import numpy as np
import t1019_alignment as prev
from t1019_alignment import s,t,E,R,D,ROOT,OLD,DEV,read,write,base,fixed,guard,norm,design,decode,solve,IdleGPU,geo,SCRIPTS
import t1022_recount
OUT=R/'t1022_chord';AUTH=D/'T1022_CHORD_AUTHORIZATION.json';PROTOCOL=D/'T1022_CHORD_PROTOCOL.md'
s.pilot.OUT,s.pilot.AUTH=OUT,AUTH
def chord(u,v,cold):
    if u[0]+v[0]<=0:raise ValueError('degenerate goal geometry')
    if cold:
        a=complex(*u);b=complex(*v)
        h=0.
        for _ in range(6):
            z=complex(math.cos(h/2),math.sin(h/2))
            h+=2*(a/z-b*z).imag/(a/z+b*z).real
        assert abs(((a-b*z*z)/z).imag)<1e-10
        return h
    return 2*math.atan2(u[1]-v[1],u[0]+v[0])
def synthetic():
    def rot(h):return complex(math.cos(h),math.sin(h))
    u=1.2-.07j;cases=[]
    for angle,slide in [(0.,0.),(.09,0.),(-.07,0.),(.05,.025)]:
        goal=(u-rot(angle/2)*complex(.085,slide))/rot(angle)
        v=[chord([u.real,u.imag],[goal.real,goal.imag],cold) for cold in [False,True]]
        assert abs(v[0]-v[1])<1e-12
        err=abs(v[0]-angle)
        assert err>1e-3 if slide else err<1e-12
        cases.append([angle,slide,err])
    return cases
def geom_feature(x,a,old,cold):
    g=x[:,51:53]*10
    theta=np.array([chord(g[0],p,cold) for p in g])
    if cold:
        pack=np.c_[1-x[:,:48],x[:,48:57],x[:,117:119]]
        for row,h in zip(pack,theta):row[49],row[50]=-math.sin(h),math.cos(h)
        res=geo.features(pack,a)
    else:
        z=x.copy();z[:,49]=-np.sin(theta);z[:,50]=np.cos(theta)
        res=geo.feat.observation(z,a,False)
    assert res is not None and np.isfinite(res).all()
    return np.r_[res[:10],old[10:]],theta
def go():
    import torch as T
    T.set_num_threads(1)
    assert os.sched_getaffinity(0)=={14} and s.workers._resources()[0]==s.workers.CORES
    assert shutil.disk_usage(R).free>40*2**30
    for name in ['T1019_ALIGNMENT','T1020_TIMING','T1021_TRANSFER']:
        spec=read(D/(name+'_AUTHORIZATION.json'));assert fixed.base.service.startticks(spec['service_pid'])!=spec['service_ticks']
    seal=prev.OUT/'LOCAL_READBACK.json';assert fixed.sha(seal)=='dec91f78f3a57050708ee5591f3d535eb2cd2bff3db2c208e31d9230ae0312d0'
    t.check_receipt(seal)
    assert fixed.sha(R/'t1021_evidence/LOCAL_READBACK.json')=='c8253c28a34328c0f2f00e8208a5e361965c56d1b851c1f41f4d280612bebcd4'
    deps=[Path(__file__).resolve(),E/'t1022_recount.py',E/'t1022_finish.py',PROTOCOL,prev.OUT/'AUDIT.json',seal,prev.AUTH,E/'t1019_geometry.py',E/'t1019_alignment.py',E/'t1007_features.py',E/'t1005_beams.py',E/'t1016_response.py',DEV,DEV.parent/'scan_features.py',E/'t988_workers.py',E/'t1014_readback.py',*SCRIPTS]
    pins={base.pin(f):fixed.sha(f) for f in deps}
    for name,h in read(prev.AUTH)['inputs'].items():
        if any('/'+folder+'/' in name for folder in [*prev.BATCH,'t1007_split']) or name.endswith('development.json'):
            assert pins.setdefault(name,h)==h
    assert all(fixed.sha(ROOT/k)==v for k,v in pins.items())
    write(AUTH,dict(inputs=pins,service_pid=os.getpid(),service_ticks=fixed.base.service.startticks(os.getpid()),
        seconds=900,independent_seconds=300,bytes_max=12*2**20,n=576,folds=6,full=0,synthetic=4,
        oof_ridge_solves_per_path=6,actor_updates=0,physics=0,optimizer_steps=0,seed=2026121622,cpus=[14]))
    OUT.mkdir();examples=synthetic();gpu=IdleGPU();device='cuda' if gpu.meta['enabled'] else 'cpu'
    baseline=read(prev.OUT/'AUDIT.json');rows=read(DEV);prev.layout()
    coldref={(r['dataset'],r['index']):r for slot in range(16) for r in read(OLD/f'cold/slot{slot}/RESULT.json')['rows']}
    G={k:[] for k in ['split','aligned','chord']};feat=[];cold=[];labels=[];maxerr=0.
    for batch,(name,src) in enumerate(zip(prev.BATCH,SCRIPTS)):
        raw=read(R/name/'score/RESULT.json')['rows'];cards=read(src)['cards']
        for i in range(192):
            if i%4==0:gpu.check()
            key=f'L{i:02d}';j=batch*192+i;c=cards[key];r=rows[j];q=coldref[name,i]
            assert raw[i]['key']==q['key']==key and (r['batch'],r['index'])==(batch,i)
            f=ROOT/raw[i]['source']/'trace.npz'
            assert base.pin(f) in pins and f.resolve().is_relative_to(R/name)
            with np.load(f,allow_pickle=False) as z:
                x=z['states'][:6].astype(float);pose=z['poses'][:6]
            a=np.array([raw[192+i*2+b]['action'] for b in (0,1)])
            assert norm(np.subtract(q['gaps'],r['gaps']))<1e-12
            p,ang=geom_feature(x,a,r['x'],False);pc,ac=geom_feature(x,a,q['feature'],True)
            maxerr=max(maxerr,norm(p-pc),norm(ang-ac))
            assert maxerr<1e-7
            feat.append(p);cold.append(pc);labels.append({k:q[k] for k in ('safe','center','gaps','prefix')})
            scan=np.c_[1.-x[:,:48],x[:,48:57],x[:,117:119]]
            old=r['x'];rate=geo.align(scan,a,old,True)
            yy=abs(c['org'][1][1]-c['pose'][1])-.219;v=abs(c['paths'][1][1][-1])
            for k,b,h in [('split',old,math.atan2(*x[0,49:51])-math.atan2(*x[-1,49:51])),('aligned',rate,geo.angles(x,True)[-1]),('chord',p,ang[-1])]:
                vals=dict(dist=1000*(b[7]-yy),speed=1000*(b[8]-v),yaw=1000*(h-pose[-1,2]+pose[0,2]))
                G[k].append(vals)
                if k!='chord':
                    for field,tag in [('dist','rear_mm'),('speed','rear_mmps'),('yaw','yaw_mrad')]:
                        assert abs(abs(vals[field])-baseline['geometry_rows'][j][k][tag])<1e-7
    x,xc=np.array(feat),np.array(cold)
    y=np.array([r['gaps'] for r in rows]).reshape(576,4)
    yc=np.array([r['gaps'] for r in labels]).reshape(576,4)
    truth=decode(y);assert norm(truth-baseline['truth'])<1e-12
    new=np.zeros_like(y);logs=[]
    for f in range(6):
        gpu.check();test=np.arange(576)//4%6==f;train=~test
        X,_=design(x,train,False);Z,_=design(xc,train,True)
        b,g=solve(X[train],y[train],False,False,device);h,k=solve(Z[train],yc[train],False,True,device)
        p=X[test]@b;q=Z[test]@h
        diff=max(norm(b-h),norm(p-q),norm(decode(p)-decode(q,True)),g,k)
        assert diff<1e-7 and np.array_equal(np.sign(decode(p)),np.sign(decode(q,True)))
        new[test]=p;logs.append(diff)
    gaps={k:baseline['gaps'][k] for k in ('split','aligned')};gaps['chord']=new.tolist()
    pred={k:decode(np.array(g)).tolist() for k,g in gaps.items()}
    if device=='cuda':gpu.meta.update(peak_bytes=T.cuda.max_memory_allocated())
    record=dict(geometry=G,gaps=gaps,pred=pred,truth=truth.tolist(),labels=labels,synthetic=examples,actor_updates=0,physics=0,feature_error=maxerr,checks=logs,gpu=gpu.meta)
    flags=np.array([r['prefix']>=.05 for r in labels])&(abs(truth)>=.01)
    audit={}
    for k in pred:
        err=np.array(pred[k])-truth;armed=flags&(abs(np.array(pred[k]))>1e-12)&(np.array(pred[k])*truth>0)
        rr=np.array(gaps[k])-y
        audit[k]=dict(correct=int(armed.sum()),rmse=float(np.mean(err**2)**.5),mae=float(abs(err).mean()),
            motion=float(1000*abs(rr[1::2,1::2]-rr[::2,1::2]).mean()))
        for field in ('yaw','speed','dist'):
            a=np.array([d[field] for d in G[k]])
            audit[k][field]=float(abs(a).mean());audit[k][field+'_change']=float(abs(a[1::2]-a[::2]).mean())
    record['primary']=audit
    guard();assert all(fixed.sha(ROOT/k)==v for k,v in pins.items())
    write(OUT/'OOF.json',record)
    assert sum(f.stat().st_size for f in [AUTH,OUT/'OOF.json',*deps[:4]])<10*2**20
    t.receipt([AUTH,OUT/'OOF.json',*deps[:4]],OUT/'LOCAL_READBACK.json')
    print('NUMERIC',audit,gpu.meta,max(logs))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not AUTH.exists() and not OUT.exists()
        try:go()
        except BaseException:
            if OUT.exists():write(OUT/'FAILURE.json',dict(trace=traceback.format_exc()))
            raise

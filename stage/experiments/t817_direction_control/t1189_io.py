"""T1189 file boundaries and fixed 2 ms kinematics."""
from t1178_control import *
import numpy as np, math, gzip
SOURCE=R/'t1184_wheel_constraint'
OLD=R/'t1187_segment_geometry'
TRAIN=C/'physical'
H=.002; RAD=.12
WHEEL=[8,10,11,12]; STEER=[7,9]; OFF=np.array([[.30,.27],[.30,-.27],[-.30,.27],[-.30,-.27]],float)
def wrap(x):
    return math.atan2(math.sin(float(x)),math.cos(float(x)))
def yaw(q):
    w,x,y,z=map(float,q[3:7])
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def rot(z,a):
    c=math.cos(a);s=math.sin(a)
    return complex(z.real*c+z.imag*s,-z.real*s+z.imag*c)
def names():
    p=sorted((TRAIN).glob('slot*/T1097*-B*/ticks.jsonl.gz'),key=lambda f:f.parent.name)
    return [f.parent.name for f in p],p
def source_arrays(route,k):
    fn=SOURCE/f'{route}{k}.npy'; src=load(SOURCE/f'{route}{k}.json')
    verify(src['arrays'])
    q=np.load(fn,allow_pickle=False,mmap_mode='r')[:,:101,:].copy()
    assert q.shape==(572,101,13) and np.isfinite(q).all()
    return q,sha(fn)
def seal_prediction(route,k,calc):
    role=os.environ['STAGE_ROLE']; assert role==route+str(k)
    out=start(role); assert not (out/'INDEPENDENT_START.json').exists()
    if route=='COLD': assert not (out/f'MAIN{k}_START.json').exists()
    q,h=source_arrays(route,k); result=calc(q)
    assert result.shape==(572,101,13) and np.isfinite(result).all()
    fn=out/f'{role}.npy'
    with fn.open('xb') as f: np.save(f,result,allow_pickle=False);f.flush();os.fsync(f.fileno())
    finish(out,role,'PREDICTION_SEALED',arrays={rel(fn):sha(fn)},source_hash=h,labels_read=False,
           read_other=False,steps=0,forecast_steps=57200,physics=0,policy_queries=0)
def inputs(out):
    allq={}; hs={}
    for route in ('COLD','MAIN'):
        for k in (5,6):
            x=load(out/f'{route}{k}.json'); assert x['status']=='PREDICTION_SEALED' and not x['labels_read']
            verify(x['arrays']); a=np.load(ROOT/next(iter(x['arrays'])),allow_pickle=False)
            assert a.shape==(572,101,13); allq[route+str(k)]=a;hs[route+str(k)]=x['source_hash']
    return allq,hs
def read_segment(path,start):
    rows=[]; end=0
    with gzip.open(path,'rt') as f:
        for i,line in enumerate(f,1):
            x=json.loads(line); assert x['step']==i; end=i
            if start<=i<=start+100: rows.append(np.asarray(x['qpos'][:13],float))
    assert end>500 and all(len(x)==13 for x in rows)
    m=max(0,min(100,end-start))
    assert len(rows)==m+1 if m else len(rows)==0
    return np.asarray(rows),end
def metric_rows(pred,act,m):
    # Scalar reference. Labels are consumed only here, after all prediction files exist.
    out=[]
    for j in range(1,m+1):
        pa,pb=pred[j-1],pred[j]; aa,ab=act[j-1],act[j]
        yp,yq=yaw(pa),yaw(pb); ya,yb=yaw(aa),yaw(ab)
        dp=complex(pb[0]-pa[0],pb[1]-pa[1]); da=complex(ab[0]-aa[0],ab[1]-aa[1])
        lp=rot(dp,-yp);la=rot(da,-ya)
        world=rot(da-dp,-ya);proj=rot(dp,-ya)-rot(dp,-yp);res=la-lp
        assert abs((world+proj-res).real)<1e-9 and abs((world+proj-res).imag)<1e-9
        wp=wrap(yq-yp)/H; wa=wrap(yb-ya)/H
        angp=np.array([wrap(pb[z]-pa[z]) for z in WHEEL])/H
        anga=np.array([wrap(ab[z]-aa[z]) for z in WHEEL])/H
        vp=np.array([lp.real/H,lp.imag/H]); va=np.array([la.real/H,la.imag/H])
        deltap=np.array([pa[7],pa[9],0.,0.]); deltaa=np.array([aa[7],aa[9],0.,0.])
        up=np.array([(vp[0]-wp*y)*math.cos(d)+(vp[1]+wp*x)*math.sin(d) for (x,y),d in zip(OFF,deltap)])
        ua=np.array([(va[0]-wa*y)*math.cos(d)+(va[1]+wa*x)*math.sin(d) for (x,y),d in zip(OFF,deltaa)])
        we=RAD*(anga-angp); se=(RAD*anga-ua)-(RAD*angp-up)
        out.append(dict(res=np.array([res.real,res.imag]),world=np.array([world.real,world.imag]),
                        pose=np.array([proj.real,proj.imag]),yaw=wrap(yb-yq),
                        wheel=we,slip=se,roll=ua-up))
    return out
def summarize(rows):
    n=len(rows)
    z=lambda key: np.sum([r[key] for r in rows],axis=0).tolist() if rows else ([0.,0.] if key in ('res','world','pose') else 0.)
    wheel=np.sum([r['wheel'] for r in rows],axis=0).tolist() if rows else [0.]*4
    slip=np.sum([r['slip'] for r in rows],axis=0).tolist() if rows else [0.]*4
    roll=np.sum([r['roll'] for r in rows],axis=0).tolist() if rows else [0.]*4
    return dict(n=n,res_mm=[1000*x for x in z('res')],world_mm=[1000*x for x in z('world')],
      pose_mm=[1000*x for x in z('pose')],yaw_mrad=(1000*rows[-1]['yaw'] if rows else 0.),
      wheel_mm=[1000*H*x for x in wheel],slip_mm=[1000*H*x for x in slip],
      roll_mm=[1000*H*x for x in roll],
      left_wheel_mm=1000*H*(wheel[0]+wheel[2])/2,right_wheel_mm=1000*H*(wheel[1]+wheel[3])/2,
      front_wheel_mm=1000*H*(wheel[0]+wheel[1])/2,rear_wheel_mm=1000*H*(wheel[2]+wheel[3])/2,
      left_slip_mm=1000*H*(slip[0]+slip[2])/2,right_slip_mm=1000*H*(slip[1]+slip[3])/2,
      front_slip_mm=1000*H*(slip[0]+slip[1])/2,rear_slip_mm=1000*H*(slip[2]+slip[3])/2,
      identity_max_m=float(max([abs((r['world']+r['pose']-r['res'])).max() for r in rows],default=0.))
    )

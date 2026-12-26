from t1178_control import *
import numpy as np, math
def heading(q):
    w,x,y,z=q[...,3],q[...,4],q[...,5],q[...,6]
    return np.stack([1-2*(y*y+z*z),2*(x*y+w*z)],-1)
def build(role):
    out=start(role); assert role in ('COLD5','MAIN5')
    tag='COLD5' if role=='COLD5' else 'MAIN5'
    paths=[R/'t1178_ego'/(tag+'.npy'),R/'t1181_visible_state'/(tag+'.npy'),R/'t1184_wheel_constraint'/(tag+'.npy')]
    for p in paths: assert p.is_file()
    a,b,c=[np.load(p,allow_pickle=False) for p in paths]
    assert all(x.shape==(572,401,13) and x.dtype==np.float64 for x in (a,b,c))
    # No label or group metadata is read. Every correction is fixed as the equal
    # average of the three already-sealed, identical-input forecasts.
    h=heading(c[:,:-1]); h=h/np.linalg.norm(h,axis=2,keepdims=True)
    def longitudinal(x):
        d=np.diff(x[:,:,:2],axis=1)
        return (d*h).sum(2)
    u0,u1,u2=[longitudinal(x) for x in (a,b,c)]
    residual=u2-(u0+u1+u2)/3.
    correction=-np.cumsum(residual,axis=1)
    assert correction.shape==(572,400) and np.isfinite(correction).all()
    target=out/(role+'.npy')
    with target.open('xb') as f: np.save(f,correction,allow_pickle=False)
    assert np.array_equal(np.load(target,allow_pickle=False),correction)
    names=sorted(load(R/'t1184_wheel_constraint'/(tag+'.json'))['findings'])
    assert len(names)==572
    meta={n:dict(input=load(R/'t1184_wheel_constraint'/(tag+'.json'))['findings'][n]['input'],
                 first=float(correction[i,:100].sum()),
                 continuation=float(correction[i,100:].sum()),
                 full=float(correction[i,-1])) for i,n in enumerate(names)}
    finish(out,role,'FORECAST_SEALED',labels_read=False,read_future=False,
           source=[rel(p) for p in paths],source_sha=[sha(p) for p in paths],
           arrays={rel(target):sha(target)},findings=meta,shape=list(correction.shape),
           method='equal_mean_longitudinal_residual',fold_rule='T1192-fold-v1')
def run():
    build(os.environ['STAGE_ROLE'])
if __name__=='__main__':run()

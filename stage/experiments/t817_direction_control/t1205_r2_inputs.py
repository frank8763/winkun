"""Source lineage and independent decoding of only decision-visible fields."""
from t1205_io import *
from t1091_r1_cold import check_units
from t1178_engine import decision
preflight=R/'t1205_body_yaw_rear_tilt_r1c'
base_dir=R/'t1205_body_yaw_rear_tilt_r2_baseline'
cols=['y_mm','yaw_mrad']+[s+t for s in ('L_','R_') for t in ('x_mm','y_mm','azimuth_mrad','elevation_mrad')]

def read_input(p,bounds,cold):
    if cold:
        return causal(p,*bounds)
    def pick(line,key):
        marker=b'"'+key+b'":'
        assert line.count(marker)==1
        return line.partition(marker)[2]
    def array(line,key):
        return json.loads(pick(line,key).partition(b']')[0]+b']')
    frames=[]
    with p.open('rb') as f:
        next(f)
        for k in range(1,7):
            row=next(f)
            assert int(pick(row,b'k').partition(b',')[0].split(b'}')[0])==k
            part=pick(row,b'packet').partition(b'"query":')[0]
            assert int(part.rpartition(b'"step":')[2].partition(b',')[0])==100*k
            assert abs(float(part.rpartition(b'"time":')[2].split(b'}')[0].split(b',')[0])-k/5)<1e-10
            frames.append(array(row,b'packet'))
    a=array(row,b'a')
    keys=[pick(row,name).split(b'"')[1].decode() for name in (b'observation_hash',b'action_hash')]
    assert keys==[digest(frames),digest(a)]
    h=np.array(frames);v=np.array(a)
    assert h.shape==(6,120) and v.shape==(2,) and abs(v).max()<=1
    assert (h>=bounds[0]).all() and (h<=bounds[1]).all()
    return h,v,keys

def lineage(parent,receipt,prior):
    assert sha(parent/'RECEIPT.sha256')==receipt
    pins={rel(parent/'RECEIPT.sha256'):receipt}
    for name in ('RECEIPT.sha256','SHA256.txt'):
        f=parent/name
        assert sha(f)==pins[rel(f)]
        for s in f.read_text().splitlines():
            assert pins.setdefault(s[66:],s[:64])==s[:64]
    assert all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==prior==sha(S)
    ids=set(map(tuple,load(parent/'REGISTRATION.json')['retired']))
    for d in R.glob('t1205_body_yaw_rear_tilt*'):
        if d!=parent and d.name not in ('t1205_body_yaw_rear_tilt','t1205_body_yaw_rear_tilt_r1','t1205_body_yaw_rear_tilt_r1a','t1205_body_yaw_rear_tilt_r1b','t1205_body_yaw_rear_tilt_r1c'):continue
        for f in d.iterdir():
            assert pins.setdefault(rel(f),sha(f))==sha(f)
            if f.name.endswith(('_IDENTITY.json','_START.json')) or f.name in ('REGISTRATION.json','LOCAL_READBACK.json','CLOSEOUT.json') or f.name.startswith('FAILURE_1'):
                d0=load(f)
                if d0.get('ticks'):ids.add((d0['pid'],d0['ticks']))
    return pins,ids,load(preflight/'REGISTRATION.json')['source']

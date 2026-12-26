"""Reseal the sixth-beat forecast, without any observed tail or score files."""
from t1178_control import *
import numpy as np

def run():
    role=os.environ['STAGE_ROLE']
    out=start(role)
    assert role in ('COLD_TAIL','MAIN_TAIL') and not (out/'INDEPENDENT_START.json').exists()
    cold=role=='COLD_TAIL'
    assert (not (out/'MAIN_TAIL_START.json').exists()) if cold else (out/'COLD_TAIL.json').exists()
    src=R/'t1184_wheel_constraint'
    tag='COLD6' if cold else 'MAIN6'
    item=load(src/(tag+'.json'))
    verify(item['arrays'])
    ns=sorted(item['findings'])
    raw=np.load(src/(tag+'.npy'),mmap_mode='r',allow_pickle=False)
    assert raw.shape==(572,301,13) and raw.dtype==np.float64
    q=raw[:,100:301].copy()
    actions={n:item['findings'][n]['actions'][1:3] for n in ns}
    u=np.asarray(list(actions.values()),dtype=np.float64)
    assert u.shape==(572,2,2) and np.isfinite(u).all()
    if cold:
        for i,n in enumerate(ns):
            assert np.array_equal(q[i,0],raw[i,100]) and np.isfinite(q[i]).all()
            assert np.max(abs(np.sum(q[i,:,3:7]**2,axis=1)-1))<1e-9
            assert np.max(abs(np.diff(q[i][:,[8,10,11,12]],axis=0)))<np.pi
    else:
        import torch as t
        x=t.as_tensor(q,device='cuda',dtype=t.float64)
        assert t.isfinite(x).all().item() and (x[:,:,3:7].square().sum(2)-1).abs().max().item()<1e-9
        assert x[:,:,[8,10,11,12]].diff(dim=1).abs().max().item()<np.pi
        q=x.cpu().numpy()
    target=out/(role+'.npy')
    with target.open('xb') as f:
        np.save(f,q,allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    assert np.array_equal(raw[:,100:],np.load(target,allow_pickle=False))
    finish(out,role,'POSE_ACTION_SEALED',arrays={rel(target):sha(target)},source=sha(src/(tag+'.npy')),
           command_source=sha(src/(tag+'.json')),names=ns,commands=actions,labels_read=False,read_other=False)
if __name__=='__main__':run()

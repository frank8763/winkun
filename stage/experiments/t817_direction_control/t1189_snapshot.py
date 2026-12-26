"""Archive only the already predicted pose window. No label files are opened."""
from t1178_control import *
import numpy as np
def run():
    role=os.environ['STAGE_ROLE'];out=start(role);k=int(role[-1]);cold=role.startswith('COLD')
    assert k in (5,6) and not (out/'INDEPENDENT_START.json').exists()
    if cold:assert not (out/f'MAIN{k}_START.json').exists()
    if k==6:assert all((out/f'{r}5.json').is_file() for r in ('COLD','MAIN'))
    p=R/'t1184_wheel_constraint';item=load(p/(role+'.json'));verify(item['arrays'])
    ns=sorted(item['findings']);assert len(ns)==572
    q=np.load(p/(role+'.npy'),mmap_mode='r',allow_pickle=False)[:,:101].copy()
    assert q.shape==(572,101,13) and q.dtype==np.float64
    if cold:
        for i,n in enumerate(ns):
            assert np.array_equal(q[i,0],item['findings'][n]['wheel']['q'])
            assert np.isfinite(q[i]).all() and np.max(abs(np.sum(q[i,:,3:7]**2,axis=1)-1))<1e-9
            assert np.max(abs(np.diff(q[i][:,[8,10,11,12]],axis=0)))<np.pi
    else:
        import torch as t
        x=t.as_tensor(q,device='cuda',dtype=t.float64)
        origin=t.tensor([item['findings'][n]['wheel']['q'] for n in ns],device='cuda',dtype=t.float64)
        assert t.equal(x[:,0],origin) and t.isfinite(x).all().item()
        assert (x[:,:,3:7].square().sum(2)-1).abs().max().item()<1e-9
        assert x[:,:,[8,10,11,12]].diff(dim=1).abs().max().item()<np.pi
        q=x.cpu().numpy()
    target=out/(role+'.npy')
    with target.open('xb') as f:
        np.save(f,q,allow_pickle=False);f.flush();os.fsync(f.fileno())
    assert np.array_equal(q,np.load(target,allow_pickle=False))
    finish(out,role,'PREDICTION_SEALED',arrays={rel(target):sha(target)},source=sha(p/(role+'.npy')),
        names=ns,physics=0,policy_queries=0,labels_read=False,read_other=False)
if __name__=='__main__':run()

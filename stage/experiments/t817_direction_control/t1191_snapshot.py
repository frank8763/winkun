"""Immutable fifth-beat prediction index. No score files or logs."""
from t1178_control import *
import numpy as np

def run():
    role=os.environ['STAGE_ROLE']
    out=start(role)
    assert role in ('COLD5','MAIN5') and not (out/'INDEPENDENT_START.json').exists()
    cold=role=='COLD5'
    if cold:assert not (out/'MAIN5_START.json').exists()
    else:assert (out/'COLD5.json').is_file()
    src=R/'t1184_wheel_constraint'
    arr=src/(role+'.npy')
    item=load(src/(role+'.json'))
    verify(item['arrays'])
    assert item['arrays'][rel(arr)]==sha(arr)
    val=R/'t1185_wheel_score'/('COLD_VALUE.json' if cold else 'CUDA_VALUE.json')
    plans=load(val)
    ns=sorted(item['findings'])
    z=np.load(arr,allow_pickle=False)
    assert z.shape==(572,401,13) and z.dtype==np.float64 and sorted(plans)==ns
    if cold:
        for i,n in enumerate(ns):
            assert np.isfinite(z[i]).all() and np.max(np.linalg.norm(np.diff(z[i,:,:2],axis=0),axis=1))<.02
            assert np.max(abs((z[i,:,3:7]**2).sum(1)-1))<1e-9
    else:
        import torch as t
        q=t.as_tensor(z,device='cuda',dtype=t.float64)
        assert q.isfinite().all().item() and q[:,:,:2].diff(dim=1).norm(dim=2).max().item()<.02
        assert (q[:,:,3:7].square().sum(2)-1).abs().max().item()<1e-9
    data={}
    for n in ns:
        a=item['findings'][n]
        L,hit,terms,H=plans[n]
        assert 100<L<=400 and L==min([v for v in hit if v] or [400])
        assert len(terms)==10 and len(a['goal'])==2
        data[n]=dict(goal=a['goal'],hist=a['input'][0],stop=L,hit=hit,first=H,progress=terms[0],collision=terms[5])
    assert len({i['hist'] for i in data.values()})==72
    finish(out,role,'FORECAST_INDEX_SEALED',labels_read=False,trajectory=rel(arr),trajectory_sha=sha(arr),
           metadata=sha(src/(role+'.json')),value_file=rel(val),value_sha=sha(val),data=data)
if __name__=='__main__':run()

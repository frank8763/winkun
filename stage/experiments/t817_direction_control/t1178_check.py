from t1178_control import *
from t1165_compare import match
import numpy as np,torch
def run():
    role=os.environ['STAGE_ROLE'];out=start(role);k=int(role[-1])
    a,b=[load(out/f'{r}{k}.json') for r in ('COLD','MAIN')]
    assert a['wall_ns']<load(out/f'MAIN{k}_START.json')['wall_ns'] and not a['read_other']
    stat=dict(numeric=0,exact=0,max_error=0.)
    match(a['findings'],b['findings'],stat)
    arrays=[]
    for x in [a,b]:
        verify(x['arrays'])
        v=np.load(ROOT/next(iter(x['arrays'])),allow_pickle=False)
        assert v.shape==(572,901-100*k,13) and v.dtype==np.float64
        arrays.append(torch.as_tensor(v,device='cuda'))
    delta=(arrays[0]-arrays[1]).abs()
    assert torch.isfinite(delta).all() and delta.max().item()<=1.e-9
    flags=[n for n,r in a['findings'].items() if len(r['people'])!=2]
    finish(out,role,'LOCKED',agreement=stat,numeric_poses=delta.numel(),max_pose_delta=delta.max().item(),
           max_by_channel=delta.amax((0,1)).tolist(),missing=flags,device=torch.cuda.get_device_name(),
           physics=0,policy_queries=0,init_forward=0)
if __name__=='__main__':run()

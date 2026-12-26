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
    updates=np.array([x['corrections'] for x in a['findings'].values()])
    assert updates.shape==(572,6,3,7) and updates[:,:,2].max()<=1.e-9
    info=dict(total=int(updates.shape[0]*updates.shape[1]*2),saturated=updates[:,:,1].sum((0,1)).astype(int).tolist(),
              max_roundtrip=float(updates[:,:,2].max()),abs_last=abs(updates[:,-1,0]).mean(0).tolist())
    old=R/'t1181_visible_state'
    for prefix,j in [('COLD',0),('MAIN',1)]:
        orig=load(old/f'{prefix}{k}.json')['findings']
        x=[a,b][j]['findings']
        q=np.load(old/f'{prefix}{k}.npy',mmap_mode='r',allow_pickle=False)
        assert np.array_equal(q[:,0,:],arrays[j][:,0].cpu().numpy())
        for i,(n,r) in enumerate(x.items()):
            assert all(r[w]==orig[n][w] for w in ('corrections','people','previous','goal','input'))
            assert r['actions'][0]==orig[n]['actions'][0] and r['wheel']['q']==q[i,0].tolist()
    delta_w=np.asarray([np.subtract(v['wheel']['after'],v['wheel']['before']) for v in a['findings'].values()])
    info.update(wheel_update_abs_mean=np.abs(delta_w).mean(0).tolist(),start_matches_original=True)
    flags=[n for n,r in a['findings'].items() if len(r['people'])!=2]
    finish(out,role,'LOCKED',agreement=stat,observations=info,numeric_poses=delta.numel(),max_pose_delta=delta.max().item(),
           max_by_channel=delta.amax((0,1)).tolist(),missing=flags,device=torch.cuda.get_device_name(),
           physics=0,policy_queries=0,init_forward=0)
if __name__=='__main__':run()

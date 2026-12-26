from t1178_control import *
import numpy as np,math
A=R/'t1178_ego'
B=R/'t1179_ego_score'
D0=R/'t1175_progress'
Y=R/'t1177_rear_projection'
def sign(v):return int(v>1.e-10)-int(v< -1.e-10)
import torch as t
def dev(a):return t.as_tensor(np.asarray(a),device='cuda',dtype=t.float64)
def run():
    out=start('MAIN');f=load(B/'MAIN.json')['findings']
    old=load(Y/'MAIN.json')['findings']['rows']
    people=load(R/'t1176_goal_frame/CUDA_FORECAST.json')
    packet=load(A/'MAIN6.json')['findings']
    keys=sorted(f['rows'])
    assert keys==list(packet)
    five,six=[dev(np.load(A/('MAIN'+k+'.npy'),allow_pickle=False)[:,idx,:]) for k,idx in [('5',100),('6',0)]]
    diff=(five-six).abs().amax(1)
    yy=dev([[f['rows'][n][2]['6']['last'][1],old[n][3][2],old[n][4][2]] for n in keys])
    gap=t.cat([yy,-yy.diff(dim=1)],dim=1)
    people_delta=(dev([packet[n]['people'] for n in keys])-dev([people[n][1] for n in keys])).abs().max()
    assert people_delta.item()==0.
    arms={}
    for n,offset,d in zip(keys,diff.tolist(),gap.tolist(),strict=True):
        end,event,record=f['rows'][n];legs={}
        assert old[n][:2]==[end-600,event]
        for k,x in record.items():
            u=np.array(x['du']);assert np.all(u[0]==0.)
            def channels(h):
                a=np.array(h)
                return [*a[:2].tolist(),float(a[2::2].max()),float(a[3::2].max())]
            early=channels(x['nodes']['100']) if '100' in x['nodes'] else []
            legs[k]=[end-100*int(k),early,channels(x['nodes']['pre']),float(u.max())]
        arms[n]=[offset,legs,d,event,record['6']['first'][1]]
    health()
    hist=load(D0/'MAIN.json')['findings']['pairs']
    groups=sorted({s[:-3] for s in f['pairs']})
    ids=[g+':'+j for g in groups for j in ('01','23')]
    actual=dev([hist[k][4][::2] for k in ids])
    estimated=dev([f['pairs'][k][3] for k in ids])
    score=dev([f['pairs'][k][1] for k in ids])
    assert (actual.sum(1)-score[:,3]).abs().max().item()<=1.e-9
    assert (estimated.sum(1)-score[:,6]).abs().max().item()<=1.e-9
    non_progress=(score[:,7]-score[:,6])-(score[:,0]-score[:,3])
    full=t.cat([score[:,[0,7]],t.stack([actual,estimated],2).flatten(1),estimated-actual,non_progress[:,None]],1)
    order=full.reshape(143,2,9)
    inter=t.einsum('j,ijk->ik',dev([-1.,1.]),order)
    assert full.is_cuda and t.isfinite(full).all()
    finish(out,'MAIN','CUDA',device=t.cuda.get_device_name(),physics=0,policy_queries=0,findings=dict(
        arms=arms,pairs=dict(zip(ids,full.tolist())),inter=dict(zip(groups,inter.tolist()))))
if __name__=='__main__':run()

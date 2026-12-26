"""Compute box corner certificates and factorial contrasts on CUDA."""
import numpy as np,json
from t1162_control import start,finish,load,R,health
import t1091_r1_exporter as x
def run():
    out=start('MAIN')
    import torch
    fam=sorted(load(R/'t1097_returns/split_manifest.json')['TRAIN'])
    assert len(fam)==32 and all(x.partition(n)=='TRAIN' for n in fam)
    cards=load(R/'t1097_returns/REGISTRATION.json')['cards']
    names=sorted(n for n,c in cards.items() if c['layout'] in fam)
    assert len(names)==72 and all(cards[v]['split']=='TRAIN' for v in names)
    seen=set()
    cloud=[]
    hist={}
    existing=set()
    obs=set()
    for line in (R/'t1098_readout/preflight/manifest.jsonl').open('rb'):
        if b'"split":"TRAIN"' not in line:continue
        z=json.loads(line)
        h=z.pop('row_hash')
        assert x.digest(z)==h and h not in seen and z['split']=='TRAIN' and z['start_id'] in names
        seen.add(h)
        assert x.digest(z['action_normalized'])==z['action_hash'] and x.digest(z['label'])==z['label_hash']
        existing.add((z['observation_hash'],z['action_hash']))
        if z['decision_index']!=5:continue
        v=z['start_id']
        assert hist.setdefault(v,z['observation_hash'])==z['observation_hash']
        obs.add((v,z['branch']))
        if z['eligible_regression']:cloud.append((z['layout_family_id'],z['action_normalized']))
    assert len(seen)==len(existing)==2214 and len(cloud)==360 and obs=={(n,b) for n in names for b in range(9)}
    low=np.array(x.LOW)
    step=(np.array(x.HIGH)-low)/[8,22]
    ij=np.indices((8,22)).reshape(2,-1).T
    points=(low+(ij+.5)*step).astype('f4').astype(float)
    sign=np.array([[-1,-1],[1,1],[-1,1],[1,-1]])
    corners=low+(ij[:,None,:]+.5)*step+sign*(step/2+2.**-24)
    health()
    def cuda(a):return torch.as_tensor(a,dtype=torch.float64,device='cuda')
    C=cuda(corners)
    A=cuda(points)
    far=torch.linalg.vector_norm(C-A[:,None],dim=2).amax(1).tolist()
    D=torch.cdist(C.flatten(0,1),cuda(np.array([a for _,a in cloud])),compute_mode='donot_use_mm_for_euclid_dist')
    r=load(out/'REGISTRATION.json')['source']['radius']
    covered=(D.view(176,4,360).amax(1)<=r).tolist()
    u,v=A.T
    matrix=torch.stack([torch.ones_like(u),u,v,u*v],dim=-1).view(4,2,11,2,4).transpose(1,2).reshape(44,4,4)
    det={str(i):val for i,val in enumerate(torch.linalg.det(matrix).abs().tolist())}
    table={}
    for k,(i,j) in enumerate(ij.tolist()):
        t=i//2*11+j//2
        f,g=fam[t%32],fam[(t+15)%32]
        assert cards[f+'-V0']['mirror']!=cards[g+'-V0']['mirror']
        targets=sorted([f+'-V0',f+'-V1',g+'-V0']+([f+'-V2'] if f+'-V2' in names else []))
        a=points[k].tolist()
        for name in targets:assert (hist[name],x.digest(a)) not in existing
        owners=sorted({family for ok,(family,_) in zip(covered[k],cloud) if ok})
        table[str(k)]=dict(a=a,t=t,starts=targets,worst=far[k],old=owners)
    finish(out,'MAIN','CUDA_DESIGN_ONLY',device=torch.cuda.get_device_name(),findings=dict(table=table,det=det,hist=hist))
if __name__=='__main__':run()

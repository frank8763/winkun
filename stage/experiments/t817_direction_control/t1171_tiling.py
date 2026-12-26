"""Vector distance certificates, no development decoding."""
from t1168_io import *
import numpy as np
import t1091_r1_exporter as x
def run():
    out=start('MAIN')
    import torch as t
    def gpu(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    refs=load(C/'REGISTRATION.json')['cards']
    v0=sorted(n for n in refs if n.endswith('-V0'))
    assert len(v0)==32 and all(refs[n]['mirror']==i%2 and x.partition(n[:-3])=='TRAIN' for i,n in enumerate(v0))
    tr=load(R/'t1168_real_support/TRAIN.json')['findings']
    hist=load(R/'t1166_train_cover/MAIN.json')['findings']['hist']
    hist={k:hist[k] for k in v0}
    known={(z['observation_hash'],z['action_hash']) for z in read('TRAIN')}
    known|={(v[0],x.digest(v[1])) for v in tr['rows'].values()}
    assert len(known)==4266
    xy=[(refs[f+'-V0']['mirror'],u,v) for f,k,u,v in tr['new']+tr['old'] if k==5]
    assert len(xy)==756 and all(z['split']=='TRAIN' for z in refs.values())
    lo=np.array([.08,-.96]); hi=np.array([.76,.96])
    step=(hi-lo)/[8,22]; eps=2.**-24
    mid=lo+(np.indices((8,22)).reshape(2,-1).T+.5)*step
    center=mid.astype('f4').astype(float)
    for m in range(2):assert all((m,*a) in xy for a in center)
    half=np.abs(mid-center)+step/2+eps
    far=t.stack([t.linalg.vector_norm(gpu(half-v*step/8),dim=1) for v in np.eye(2)]).amax(0).tolist()
    assert max(far)<.055
    points=lo+np.indices((9,23)).reshape(2,-1).T*step
    points[11::23,1]=0
    vertices=points.astype('f4').astype(float)
    lower=np.maximum(lo,points-step/8)-eps
    upper=np.minimum(hi,points+step/8)+eps
    corners=gpu(np.where(np.array([[0,0],[0,1],[1,0],[1,1]])[None,:,:],upper[:,None],lower[:,None]))
    health()
    worst=t.linalg.vector_norm(corners-gpu(vertices)[:,None],dim=-1).amax(1).tolist()
    prev=[]
    for m in (0,1):
        coords=gpu([[u,v] for side,u,v in xy if side==m])
        distances=t.cdist(corners.flatten(0,1),coords,compute_mode='donot_use_mm_for_euclid_dist')
        prev.append(distances.view(207,4,-1).amax(1).amin(1).tolist())
    table={}
    for i,a in enumerate(vertices.tolist()):
        values=[row[i] for row in prev]
        starts=[]
        for m,d in enumerate(values):
            if d<=.055:continue
            name=v0[m::2][i%16]
            identity=(hist[name],x.digest(a))
            assert identity not in known
            known.add(identity)
            starts.append(name)
        table[str(1000+i)]=dict(a=a,starts=starts,old=values,vertex=worst[i])
    finish(out,'MAIN','GPU_CERTIFICATE',device=t.cuda.get_device_name(),
           findings=dict(table=table,hist=hist,core={str(i):v for i,v in enumerate(far)}))
if __name__=='__main__':run()

from t1203_register import *
import torch as t
def gpu(z):return t.as_tensor(z,dtype=t.float64,device='cuda')
def view():
    z=load(U/'GPU_EVAL.json')['data']['grid']
    keys=sorted(z)
    d=gpu([[z[k][6],z[k][2][1],z[k][7][1]] for k in keys])
    scores=t.stack([d[:,0],-d[:,1],-d[:,2],d[:,2]-d[:,1]],1)
    assert scores.shape==(2052,4)
    return {k:[z[k][0][0],z[k][1],val] for k,val in zip(keys,scores.tolist(),strict=True)}
def audit(out):
    assert load(out/'CHECK.json')['status']=='VIEW_SEALED'
    pr=load(out/'MAIN_VIEW.json')['findings']
    y=load(G/'TRAIN.json')['findings']['rows']
    assert pr.keys()==y.keys() and all(y[k][:2]==pr[k][:2] for k in pr)
    ix=sorted(k for k in pr if y[k][3]=='rear' and y[k][2]==300)
    jx=sorted(k for k in pr if y[k][3]=='none')
    assert len(ix)==5 and len(jx)==775 and all(y[k][2]==300 for k in jx)
    delta=gpu([pr[k][2] for k in ix])[:,None]-gpu([pr[k][2] for k in jx])[None]
    assert float((delta[:,:,2:].sum(2)-delta[:,:,1]).abs().max())<=1e-9
    a=delta.le(0)
    flags=t.cat([a,a[:,:,[0,2]].all(2,keepdim=True),a[:,:,1:3].all(2,keepdim=True),a.all(2,keepdim=True)],dim=2)
    idx=(2*a[:,:,2].long()+a[:,:,1].long()).ravel().tolist()
    pairs=zip(delta.reshape(-1,4).tolist(),flags.reshape(-1,7).tolist(),idx,strict=True)
    keys=[(i,j) for i in ix for j in jx]
    return {i+'|'+j:[d,f,['kept','new','fixed','persistent'][n],i.split('-B')[0]==j.split('-B')[0]]
            for (i,j),(d,f,n) in zip(keys,pairs,strict=True)}
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    finish(out,role,'CUDA',findings=view() if role=='MAIN_VIEW' else audit(out))

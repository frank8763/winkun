"""Independent batched CUDA endpoint decomposition with factorial incidence matrix."""
from t1197_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
class Device:
    def __init__(self):self.t=t
    tensor=staticmethod(gpu)
def yaw(q):
    a,b,c,d=q[...,3:7].unbind(-1)
    return t.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
def turn(q,w):
    a,b,c,d=q[...,3:7].unbind(-1)
    u=(w*.5).cos();v=(w*.5).sin()
    return t.stack((u*a-v*d,u*b-v*c,u*c+v*b,u*d+v*a),-1)
def axle(q,T,idx):
    steps=t.arange(1,400,device='cuda')[None,:]<T[:,None]
    head=yaw(q);a=head[:,:-1];c=a.cos();s=a.sin()
    dx,dy=q[:,:,:2].diff(dim=1).unbind(-1)
    u=dx*c+dy*s;v=dy*c-dx*s
    h=head.diff(dim=1);omega=t.atan2(h.sin(),h.cos())
    arc=.12*q[:,:,11:13].diff(dim=1)
    assert arc.abs().max().item()<.12*math.pi
    slip=arc-t.stack([u-.27*omega,u+.27*omega],2)
    w=t.cat([arc,slip],2)*c[:,:,None]
    z=t.cat([w,(-v*s)[:,:,None]],2)
    total=(z*steps[:,:,None]).sum(1)
    assert (total@gpu([.5,.5,-.5,-.5,1])-q[idx,T-1,0]).abs().max().item()<=1e-9
    return total
def rank(rows,field):
    p=sorted(k for k,r in rows.items() if r['event']=='rear' and r['T']==400)
    a=sorted(k for k,r in rows.items() if r['event']=='none')
    def stack(ns):
        return gpu([[rows[k]['rear'][j] for j in [field,'actual','pred']]+rows[k]['rear']['phi'] for k in ns])
    z=stack(p)[:,None]-stack(a)[None]
    assert z.shape==(5,379,11)
    val=z[:,:,0];shift=val-z[:,:,2]
    assert (z[:,:,1]+z[:,:,3:].sum(2)+shift-val).abs().max().item()<=1e-9
    bad={}
    for i,j in (val>=-1e-10).nonzero().tolist():
        k,l=p[i],a[j];x=rows[k];y=rows[l];d=z[i,j].tolist()
        bad[k+'|'+l]=dict(actual=d[1],delta=d[0],phi=d[3:],time_shift=shift[i,j].item(),
                   same_fold=x['fold']==y['fold'],same_history=x['history']==y['history'])
    return dict(total=val.numel(),reversed=int((val>1e-10).sum()),ties=int((val.abs()<=1e-10).sum()),
                within=sum(v['same_fold'] for v in bad.values()),shared=sum(v['same_history'] for v in bad.values()),bad=bad)
def run():
    out=start('MAIN')
    f,pred,d,model,paths,cards,ref=evidence(out,'MAIN')
    geometry,=pure('t1182_main.py',['geometry'])
    dev=Device();names=sorted(paths);N=len(names)
    car=np.zeros((N,400,13));events=[];length=[];count=0;labels=[]
    for i,n in enumerate(names):
        if i%48==0:health()
        with gzip.open(paths[n],'rb') as fp:
            raw=[json.loads(line) for j,line in enumerate(fp) if j>=499]
        h=len(raw)-1
        assert [x['step'] for x in raw]==list(range(500,501+h)) and 100<h<=400
        car[i,:h]=[x['qpos'][:13] for x in raw[:-1]]
        car[i,h:]=car[i,h-1]
        who=raw[-1]['contact']
        event='none' if not who else {'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[who[0]]
        w=ref['arms'][n];m=f['arms'][n]
        assert [h,event,m['event'],m['step']]==[w['T'],w['event'],w['forecast_event'],w['forecast_first']]
        assert abs(m['Q']-w['q'][3])<=1e-9
        length.append(h);events.append(event);count+=h+500
        labels.append(cards[n.rsplit('-B',1)[0]])
    assert all(v['split']=='TRAIN' and v['radius'][:2]==[.22,.22] for v in labels)
    q=gpu(car);P=gpu(pred);T=t.tensor(length,device='cuda');idx=t.arange(N,device='cuda')
    heading=yaw(q[:,0]);c=heading.cos();s=heading.sin()
    rot=t.stack((c,-s,s,c),1).reshape(N,2,2)
    home=q[:,:1,:2]
    loc=(q[:,:,:2]-home)@rot
    Q=t.cat([loc,q[:,:,2:3],turn(q,-heading[:,None]),q[:,:,7:]],2)
    change=axle(P,T,idx)-axle(Q,T,idx)
    V=gpu([v['velocity'][:2] for v in labels]);O=gpu([v['origin'][:2] for v in labels])
    real=t.cat(((O-home+V)@rot,V@rot),2)
    est=gpu([f['arms'][n]['people'] for n in names])
    x=Q[idx,T-1];y=P[idx,T-1]
    masks=t.arange(256,device='cuda')
    bits=((masks[:,None]>>t.arange(8,device='cuda'))&1).bool()
    select=bits[:,[0,1,3,3,3,3,3,4,5,4,5,5,5]]
    take=bits[:,[6,6,7,7]]
    group=[];ends=[]
    for i in range(0,N,48):
        health();j=min(i+48,N)
        qa=x[i:j,None];qb=y[i:j,None]
        st=t.where(select[None],qb,qa)
        delta=t.where(bits[None,:,2],yaw(qb),yaw(qa))-yaw(st)
        st[:,:,3:7]=turn(st,delta)
        people=t.where(take[None,None],est[i:j,:,None],real[i:j,:,None])
        at=people[:,:,:,:2]+people[:,:,:,2:]*T[i:j,None,None,None].double()*.002
        poses=st[:,None].expand(-1,2,-1,-1).reshape(-1,13)
        raw=geometry(dev,poses,at.reshape(-1,2),np.full(len(poses),.22),model)
        space=gpu(raw).reshape(j-i,2,256,5)
        ends.append(space[:,:,[0,255],:]);group.append(space.amin(3))
    G=t.cat(group);E0=t.cat(ends)
    assert (G[:,:,-1]-gpu(d)[idx,T-1]).abs().max().item()<=1e-9
    # A row of this matrix gives each coalition's signed coefficient.
    fac=gpu([math.factorial(j) for j in range(9)])
    sizes=bits.sum(1,keepdim=True)-bits.long()
    W=fac[sizes]*fac[7-sizes]/fac[8]*(2*bits.long()-1)
    phi=G@W
    assert (phi.sum(2)-(G[:,:,255]-G[:,:,0])).abs().max().item()<=1e-9
    peak=t.stack([(G[:,:,bits[:,j]]-G[:,:,~bits[:,j]]).abs().amax(2) for j in range(8)],2)
    parts=t.tensor(PART,device='cuda')[E0.argmin(3)]
    rows={};store=[v.tolist() for v in (change,y[:,:2]-x[:,:2],E0,phi,peak,parts)]
    for i,n in enumerate(names):
        m=f['arms'][n]
        ax,pos,end,ph,pk,pt=[v[i] for v in store]
        row=dict(event=events[i],T=length[i],forecast=m['event'],step=m['step'],fold=m['fold'],
                 history=m['input'][0],axle=ax,xy=pos)
        for j,key in enumerate(['front','rear']):
            row[key]=dict(actual=min(end[j][0]),pred=min(end[j][1]),minimum=m['minimum'][j],
                phi=ph[j],peak=pk[j],parts=pt[j],component_gaps=end[j])
        rows[n]=row
    done(out,'MAIN',rows,G.cpu().numpy(),{z:rank(rows,z) for z in ('pred','minimum')},count)
if __name__=='__main__':run()

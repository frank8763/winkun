"""CUDA scoring: endpoint differences, Hamilton rotations, batched weighted contrasts."""
from t1198_sources import *
from t1198_gpu import gpu,features,t
class Device:
    def __init__(self):self.t=t
    tensor=staticmethod(gpu)
def close(x,y):
    assert x.shape==y.shape and (x-y).abs().amax().item()<=1e-9,(x.shape,y.shape)
def quat(x):
    a,b,c=(.5*x).unbind(-1)
    return t.stack((a.cos()*b.cos()*c.cos()+a.sin()*b.sin()*c.sin(),
        a.cos()*b.sin()*c.cos()-a.sin()*b.cos()*c.sin(),
        a.cos()*b.cos()*c.sin()+a.sin()*b.sin()*c.cos(),
        a.sin()*b.cos()*c.cos()-a.cos()*b.sin()*c.sin()),-1)
def geometry_audit(rows,names,q0,q1,att,inc,tracks,duration,raw,G,end,model):
    geometry,=pure('t1182_main.py',['geometry'])
    dev=Device();masks=t.arange(256,device='cuda')
    for axis,key,base,span in [(2,'yaw',0,3),(3,'tilt',6,4)]:
        keep=masks[(masks&(1<<axis))==0]
        bit=((keep[:,None]>>t.arange(8,device='cuda'))&1).bool()
        size=bit.sum(1)
        fac=gpu([math.factorial(j) for j in range(9)])
        weight=fac[size]*fac[7-size]/fac[8]
        for length in range(1,5):
            selected=[i for i,n in enumerate(names) if len(rows[n]['beats'])==length]
            K=length+int(axis==3)
            for start in range(0,len(selected),32):
                if start%96==0:health()
                ids=selected[start:start+32];N=len(ids)
                index=t.tensor(ids,device='cuda')
                baseq=t.where(bit[None,:,[0,1,3,3,3,3,3,4,5,4,5,5,5]],q1[index,None],q0[index,None])
                orient=t.where(bit[None,:,[2,3,3]],att[index,1,None],att[index,0,None])
                track=t.where(bit[None,None,:,[6,6,7,7]],tracks[index,1,:,None],tracks[index,0,:,None])
                person=track[:,:,:,:2]+duration[index,None,None,None]*track[:,:,:,2:]
                changes=inc[index,1:length+1] if axis==2 else inc[index,:length+1]
                changes=changes*gpu([1,0,0] if axis==2 else [0,1,1])
                zero=G[index][:,:,keep];one=G[index][:,:,keep+(1<<axis)]
                paths=[]
                for rev in [False,True]:
                    lo=base+span*int(rev)
                    if K>1:
                        H=t.tril(t.ones((K-1,K),device='cuda',dtype=t.float64))
                        if rev:H=H.flip(1)
                        points=orient[:,None]+(H@changes)[:,:,None]
                        x=baseq[:,None].expand(-1,K-1,-1,-1).clone()
                        x[:,:,:,3:7]=quat(points)
                        car=x[:,None].expand(-1,2,-1,-1,-1).reshape(-1,13)
                        pos=person[:,:,None].expand(-1,-1,K-1,-1,-1).reshape(-1,2)
                        w=geometry(dev,car,pos,np.full(len(car),.22),model)
                        raw[index,:,lo:lo+K-1]=gpu(w).amin(1).reshape(N,2,K-1,128)
                    full=t.cat((zero[:,:,None],raw[index,:,lo:lo+K-1],one[:,:,None]),2)
                    z=(full@weight).diff(dim=2)
                    if rev:z=z.flip(2)
                    target=gpu([[end[names[i]][p]['phi'][axis] for p in ['front','rear']] for i in ids])
                    close(z.sum(2),target)
                    paths.append(z)
                u,v=paths
                group=t.stack((u,v,(u+v)*.5,u-v),2).tolist()
                for i,parts in zip(ids,group,strict=True):
                    for p,values in zip(['front','rear'],parts):rows[names[i]][p][key]=values
def run():
    out=start('MAIN')
    f,Z,poses,model,paths,cards,end,G,scores,blocks=evidence(out,'MAIN')
    names=sorted(paths);N=len(names);bank=np.zeros((N,400,13));gain=np.zeros((N,400))
    count=0;labels=[];lengths=[];stops=[]
    for i,n in enumerate(names):
        if i%48==0:health()
        with gzip.open(paths[n],'rb') as fp:
            data=[json.loads(line) for j,line in enumerate(fp) if j>=499]
        H=len(data)-1;assert [v['step'] for v in data]==list(range(500,501+H))
        e=end[n];ev=data[-1]['contact']
        assert H==e['T'] and e['event']==('none' if not ev else ['front','rear'][int(ev[0][-1])])
        lengths.append(H);stops.append(f['arms'][n]['L']);count+=500+H
        bank[i,:H]=[v['qpos'][:13] for v in data[:-1]];bank[i,H:]=bank[i,H-1]
        gain[i,:H]=[v['terms'][0] for v in data[1:]]
        labels.append(cards[n.rsplit('-B',1)[0]])
    assert all(v['split']=='TRAIN' and v['radius'][:2]==[.22,.22] for v in labels)
    T=t.tensor(lengths,device='cuda');L=t.tensor(stops,device='cuda');idx=t.arange(N,device='cuda')
    car=gpu(bank);w,x,y,z=car[:,0,3:7].unbind(1)
    a=t.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c=a.cos();s=a.sin();rot=t.stack((c,-s,s,c),1).reshape(N,2,2)
    loc=(car[:,:,:2]-car[:,:1,:2])@rot
    u=(a*.5).cos()[:,None];v=(a*.5).sin()[:,None]
    w,x,y,z=car[:,:,3:7].unbind(-1)
    qr=t.stack((u*w+v*z,u*x+v*y,u*y-v*x,u*z-v*w),2)
    actual=t.cat((loc,car[:,:,2:3],qr,car[:,:,7:]),2)
    traj=features(actual);hat=gpu(Z)
    q0=actual[idx,T-1];q1=gpu(poses)[idx,T-1]
    att=t.stack((traj[idx,T-1,4:7],hat[idx,T-1,4:7]),1)
    close(quat(att[:,0]),q0[:,3:7]*q0[:,3:4].sign())
    close(quat(att[:,1]),q1[:,3:7]*q1[:,3:4].sign())
    endpoints=t.minimum(t.arange(0,401,100,device='cuda')[None],T[:,None]-1)
    dt=hat[idx[:,None],endpoints,:7]-traj[idx[:,None],endpoints]
    beats=dt.diff(dim=1)
    close(beats[:,:,:4]@gpu([-1,1,1,-1])/.54,beats[:,:,4])
    inc=t.cat([dt[:,:1,4:],beats[:,:,4:]],1)
    close(inc.sum(1),att[:,1]-att[:,0])
    old=gpu([v['origin'][:2] for v in labels]);speed=gpu([v['velocity'][:2] for v in labels])
    real=t.cat(((old+speed-car[:,:1,:2])@rot,speed@rot),2)
    people=t.stack([real,gpu([f['arms'][n]['people'] for n in names])],1)
    p=gpu(gain)
    err=((hat[:,:,7]*(t.arange(400,device='cuda')[None]<L[:,None]))-p).reshape(N,4,100).sum(2)
    close(p.sum(1),gpu([scores['arms'][n]['truth'][0] for n in names]))
    close(err.sum(1),gpu([scores['arms'][n]['terms'][0]-scores['arms'][n]['truth'][0] for n in names]))
    rows={}
    for i,(e,b,h) in enumerate(zip(err.tolist(),beats.tolist(),dt[:,0,5:].tolist(),strict=True)):
        n=names[i];size=(lengths[i]+98)//100
        rows[n]=dict(T=lengths[i],L=stops[i],event=end[n]['event'],fold=f['arms'][n]['fold'],
                 beats=b[:size],tilt0=h,progress=e,front={},rear={})
    raw=t.zeros((572,2,14,128),device='cuda',dtype=t.float64)
    geometry_audit(rows,names,q0,q1,att,inc,people,T.double()*.002,raw,gpu(G),end,model)
    truth=gpu([scores['arms'][n]['G'] for n in names]);forecast=gpu([f['arms'][n]['Q'] for n in names])
    W=t.cat((truth[:,None],forecast[:,None],err,(forecast-truth-err.sum(1))[:,None]),1)
    ids={n:i for i,n in enumerate(names)};keys=sorted(blocks)
    loc=t.tensor([[ids[n] for n in blocks[k]] for k in keys],device='cuda')
    M=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])@W[loc]
    pairs=dict(zip([k+':'+s for k in keys for s in SIDES],M[:,:6].reshape(-1,7).tolist(),strict=True))
    inter=dict(zip(keys,M[:,6].tolist(),strict=True))
    for kind,table in [('pairs',pairs),('inter',inter)]:
        ref=scores[kind]
        check=gpu(list(table.values()))
        close(t.stack((check[:,0],check[:,1],check[:,1]-check[:,2:6].sum(1)),1),
              gpu([[ref[k]['G'],ref[k]['q'][3],ref[k]['exactP'][3]] for k in table]))
    done(out,'MAIN',raw.cpu().numpy(),rows,pairs,inter,count)
if __name__=='__main__':run()

from t1178_control import *
import numpy as np, math,cmath,itertools,gzip
P=R/'t1181_visible_state'
F=R/'t1170_steer_boundary'
V=R/'t1175_progress'
angles=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
def geometry(dev,q0,points,radii,model):
    t=dev.t
    q=dev.tensor(q0)
    p=dev.tensor(points)-q[:,:2]
    r=dev.tensor(radii)
    w,i,j,k=q[:,3:7].unbind(1)
    assert (w*w+i*i+j*j+k*k-1).abs().max().item()<1e-10
    rx=t.stack((1-2*(j*j+k*k),2*(i*j+w*k)),1)
    ry=t.stack((2*(i*j-w*k),1-2*(i*i+k*k)),1)
    rz=t.stack((2*(i*k+w*j),2*(j*k-w*i)),1)
    e=rx/t.linalg.vector_norm(rx,dim=1,keepdim=True)
    dot=lambda a,b:(a*b).sum(1)
    cross=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0]
    norm=lambda v:t.linalg.vector_norm(v,dim=1)
    u,v=dot(p,e),cross(e,p)
    def rect(a,b,s,h):
        m=a.abs()-s;n=b.abs()-h
        return t.hypot(m.clamp_min(0),n.clamp_min(0))+t.maximum(m,n).clamp_max(0)-r
    planar=[rect(u,v,.43,.27)]+[rect(u+.30,v-z,.12,.035) for z in [.27,-.27]]
    generators=[.43*rx,.27*ry,.10*rz]
    inside=t.ones_like(u,dtype=t.bool)
    best=t.full_like(u,t.inf)
    for n,d in enumerate(generators):
        a,b=[w for h,w in enumerate(generators) if n!=h]
        inside&=cross(d,p).abs()<=cross(d,a).abs()+cross(d,b).abs()
        for m,h in itertools.product([-1,1],repeat=2):
            delta=p-m*a-h*b
            f=(dot(delta,d)/dot(d,d).clamp_min(1.e-32)).clamp(-1,1)
            best=t.minimum(best,norm(delta-f[:,None]*d))
    full=[t.where(inside,0.,best)-r]
    center=[]
    for idx,part in enumerate((29,31,25,27)):
        h,g,_,_=model['geom_quat'][part]
        # Tilted wheel axis in joint coordinates, including the predicted wheel spin.
        s=q[:,[11,12,8,10][idx]]
        sy=-2*h*g;sz=1-2*g*g
        vx=sz*s.sin();vy=t.full_like(s,sy);vz=sz*s.cos()
        if idx>=2:
            steer=q[:,7 if idx==2 else 9]
            vx,vy=steer.cos()*vx-steer.sin()*vy,steer.sin()*vx+steer.cos()*vy
        ax=vx[:,None]*rx+vy[:,None]*ry+vz[:,None]*rz
        az=vx*2*(i*k-w*j)+vy*2*(j*k+w*i)+vz*(1-2*(i*i+j*j))
        hxy=norm(ax)
        assert (hxy>.5).all() and (hxy**2+az**2-1).abs().max().item()<1e-9
        delta=p+(.30 if idx<2 else -.30)*rx-(.27 if idx%2==0 else -.27)*ry+.12*rz
        center.append(rect(dot(delta,e),cross(e,delta),.12,.035))
        unit=ax/hxy[:,None]
        a=(dot(unit,delta).abs()-.035*hxy).clamp_min(0)
        b=cross(unit,delta).abs()
        radius=.12*az.abs()
        # Projection onto a convex elliptical disk with the segment already removed.
        lo=t.zeros_like(a);hi=1+.12*(a+b)
        for _ in range(64):
            mid=(lo+hi)*.5
            above=(radius*a/(radius**2+mid))**2+(.12*b/(.0144+mid))**2>1
            lo=t.where(above,mid,lo);hi=t.where(above,hi,mid)
        d=t.hypot(a*hi/(radius**2+hi),b*hi/(.0144+hi))
        inside_disk=(a<=radius*t.sqrt((1-(b/.12)**2).clamp_min(0)))&(b<=.12)
        full.append(t.where(inside_disk,0.,d)-r)
    m=t.stack(full,1)
    assert m.is_cuda and m.dtype==t.float64 and t.isfinite(m).all()
    return m.cpu().numpy()

from t1177_gpu import Device
def yaw(q):
    w,x,y,z=np.moveaxis(q[...,3:7],-1,0)
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
def rotate(v,angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.stack((v[...,0]*c-v[...,1]*s,v[...,1]*c+v[...,0]*s),-1)
def times(d):
    return np.where((d<=0).any(0),1+(d<=0).argmax(0),0).tolist()
def value(q,d,r,centers):
    stop=times(d)
    h=min([t for t in stop if t] or [400])
    poses=q[:h+1]
    local=rotate(poses[:,:2]-poses[0,:2],-yaw(poses[0]))
    assert np.linalg.norm(np.diff(local,axis=0),axis=1).max()<.02
    target=np.array(r['goal'])-local
    distance=np.linalg.norm(target,axis=1)
    assert distance.min()>.35
    turn=yaw(poses)
    forward=rotate(target[1:],turn[0]-turn[1:])[:,0]/distance[1:]
    cos=np.maximum(forward,0)
    actions=np.repeat(np.array(r['actions']),100,axis=0)[:h]
    ratio=(1+actions[:,0])**2/4
    smoothness=np.square(np.diff(np.vstack((r['previous'],actions)).astype('f4'),axis=0)).sum(1).astype(float)
    obs=rotate(centers[:h]-poses[1:,None,:2],-turn[1:,None])-[.48,0.]
    x,y=obs.transpose(2,0,1)[:,:,:,None]
    l=x*np.cos(angles)+y*np.sin(angles)
    disc=.0484-(x*np.sin(angles)-y*np.cos(angles))**2
    ray=l-np.maximum(0,disc)**.5
    dist=np.where((disc>=0)&(ray>0),ray,6.).min((1,2))
    proximity=np.clip(1-dist/.28,0,1)
    collision=np.zeros(h);collision[-1]=int(any(stop))
    out=[80*(distance[0]-distance[-1]),.03*(ratio*cos).sum(),-.005*distance[1:].sum(),
         -.005*h,0.,-12.*collision.sum(),-.25*proximity@proximity,-.005*smoothness.sum(),0.,
         -.02*((ratio<.04)&(collision==0)).sum()]
    return [h,stop,list(map(float,out)),float(80*(distance[0]-distance[min(h,100)]))]
def run():
    out=start('MAIN');dev=Device()
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    fixture=np.zeros((2,13));fixture[:,3]=1;fixture[1,9]=-.25
    test=geometry(dev,fixture,np.array([[.3,-.8],[.3,-.8]]),[.22,.22],model)
    assert test[0,4]<test[0,0] and abs(test[0,4]-test[1,4])>1e-9
    data={};values={};files={p.parent.name:p for p in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    names=sorted(files);assert len(names)==572
    from t1091_r1_exporter import partition
    assert all(partition(n.split('-V')[0])=='TRAIN' for n in names)
    for k in [5,6]:
        meta=load(P/f'MAIN{k}.json');verify(meta['arrays']);r=meta['findings']
        assert list(r)==names
        q=np.load(P/f'MAIN{k}.npy',allow_pickle=False)
        data[k]={}
        for i in range(0,len(q),32):
            health()
            seq=q[i:i+32];keys=names[i:i+32];num=len(seq);steps=seq.shape[1]-1
            tracks=np.array([r[n]['people'] for n in keys])
            t=np.arange(1,steps+1)[None,:,None,None]*.002
            xy=tracks[:,None,:,:2]+t*tracks[:,None,:,2:]
            centers=seq[:,0,None,None,:2]+rotate(xy,yaw(seq[:,0])[:,None,None])
            poses=np.repeat(seq[:,:-1],2,axis=1).reshape(-1,13)
            dist=geometry(dev,poses,centers.reshape(-1,2),np.full(len(poses),.22),model).min(1).reshape(num,steps,2)
            for n,u,d,people in zip(keys,seq,dist,centers,strict=True):
                data[k][n]=(u,d,r[n]['actions'])
                if k==5:values[n]=value(u,d,r[n],people)
    snap=out/'CUDA_VALUE.json';put(snap,values);pin=sha(snap)
    arms=load(F/'MAIN.json')['findings']['arms']
    observed=0;cases={}
    for j,n in enumerate(reversed(names)):
        if j%16==0:health()
        with gzip.open(files[n],'rt') as stream:logs=[json.loads(line) for idx,line in enumerate(stream) if idx>=499]
        end=logs[-1];steps=end['step'];observed+=steps
        assert len(logs)==steps-499 and steps==arms[n][3] and end['contact']==arms[n][2]
        assert np.max(abs(np.sum([z['terms'] for z in logs[1:]],axis=0)-arms[n][6]))<1e-9
        label='none' if not end['contact'] else ['front','rear'][int(end['contact'][0].rsplit('_',1)[1])]
        record={}
        for k in [6,5]:
            y=logs[100*(k-5):]
            real=np.asarray([a['qpos'][:13] for a in y])
            p,dist,controls=data[k][n]
            count=len(y)-1;d=dist[:count];p=p[:count+1]
            def motion(x):
                t=yaw(x)
                return np.c_[rotate(x[:,:2]-x[0,:2],-t[0]),t-t[0],x[:,7:13]]
            dif=motion(p)-motion(real)
            errors=np.c_[np.linalg.norm(dif[:,:2],axis=1),np.abs(np.arctan2(np.sin(dif[:,2]),np.cos(dif[:,2]))),abs(dif[:,3:])]
            nodes={str(jj):errors[jj].tolist() for jj in range(100,len(errors),100)}
            nodes.update(end=errors[-1].tolist(),pre=errors[-2].tolist())
            actions=np.array([x['entered'] for x in y[1::100]])
            du=np.abs(np.array(controls[:len(actions)])-actions)
            assert du[0].max()==0.
            record[str(k)]=dict(nodes=nodes,du=du.tolist(),first=times(d),last=d[-1].tolist(),
                 minimum=d.min(0).tolist(),prev=d[-2].tolist(),entire=times(dist))
        cases[n]=[steps,label,record]
    assert observed==482808
    prior=load(V/'MAIN.json')['findings']['pairs'];pairs={}
    for key,v in prior.items():
        block,tile,ij=key.split(':')
        a,b=divmod(int(tile),11)
        endpoints=[block+'-B'+str(1000+22*(2*a+int(i)//2)+2*b+int(i)%2) for i in ij]
        assert endpoints==v[0]
        t=np.array([values[n][2] for n in endpoints]);delta=t[1]-t[0]
        corrected=np.array([arms[n][7] for n in endpoints])
        corrected[:,0]=t[:,0]
        total=float(np.diff(corrected.sum(1))[0])
        first=float(np.diff([values[n][3] for n in endpoints])[0])
        pairs[key]=[endpoints,v[3]+[float(delta[0]),total,float(delta.sum())],delta.tolist(),[first,float(delta[0]-first)],np.diff([arms[n][6] for n in endpoints],axis=0)[0].tolist()]
    assert sha(snap)==pin and len(pairs)==858
    prior79=load(R/'t1179_ego_score/MAIN.json')['findings']
    paired={};segments={}
    for n in names:
        end,event,x=cases[n];prev=prior79['rows'][n]
        assert prev[:2]==[end,event]
        paired[n]={}
        for k in ('5','6'):
            col=[]
            for v in (prev[2][k],x[k]):
                def selected(j):
                    if j not in v['nodes']:return []
                    y=np.asarray(v['nodes'][j])
                    return y[:2].tolist()+[float(y[[2,4]].max()),float(y[[3,5,6,7]].max())]
                col.append([int(v['first'][-1]),v['last'][-1],v['minimum'][-1],selected('100'),selected('pre')])
            paired[n][k]=col
    ids=[k for k in sorted(pairs) if k[-2:] in ('01','23')]
    new=dev.tensor([pairs[i][1] for i in ids])
    before=dev.tensor([prior79['pairs'][i][1] for i in ids])
    assert (before[:,:6]==new[:,:6]).all()
    lab=dev.tensor([prior[i][4] for i in ids])[:,[0,2]]
    pieces=dev.tensor([prior79['pairs'][i][3]+pairs[i][3] for i in ids])
    vals=dev.t.cat((lab,pieces,new[:,0:1],before[:,7:8],new[:,7:8],before[:,8:9],new[:,8:9]),1)
    signs=(vals.sign()*(vals.abs()>1e-10)).long()
    assert (lab.sum(1)-new[:,3]).abs().max().item()<1.e-9 and vals.shape==(286,11)
    segments={k:[v,s] for k,v,s in zip(ids,vals.tolist(),signs.tolist(),strict=True)}
    finish(out,'MAIN','CUDA_SCORED',physics=0,policy_queries=0,forecast=pin,device=dev.t.cuda.get_device_name(),
           findings=dict(paired=paired,segments=segments,pairs=pairs,rows=cases,plans=values,ticks_read=observed))
if __name__=='__main__':run()

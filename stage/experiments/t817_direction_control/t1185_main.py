"""Paired TRAIN diagnostics, main route. No state labels before value snapshot."""
from t1182_main import *
P=R/'t1184_wheel_constraint'

def channels(dev,q,v,rate):
    t=dev.t
    # Roll about local y. Resolve the rigid-body angular velocity along each steering axis.
    w,x,y,z=q[:,3:7].T
    rot=t.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                 2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                 2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).reshape(-1,3,3)
    yaw=t.atan2(rot[:,1,0],rot[:,0,0])
    a=t.cat((q[:,[7,9]],t.zeros_like(q[:,[7,9]])),dim=1)
    c,s=a.cos(),a.sin()
    loc=dev.tensor([[.30,.27,-.12],[.30,-.27,-.12],[-.30,.27,-.12],[-.30,-.27,-.12]])
    vx=v[:,0]*yaw.cos()+v[:,1]*yaw.sin()
    vy=v[:,1]*yaw.cos()-v[:,0]*yaw.sin()
    u=(vx[:,None]-v[:,5:6]*loc[:,1])*c+(vy[:,None]+v[:,5:6]*loc[:,0])*s
    axes=t.stack([-s,c,t.zeros_like(c)],2)
    oriented=t.bmm(axes,rot.transpose(1,2))
    longitudinal=t.stack((oriented[:,:,1],-oriented[:,:,0]),-1)
    longitudinal=longitudinal/longitudinal.norm(dim=2,keepdim=True)
    offset=t.linalg.cross(v[:,None,3:6],loc[None,:,:])
    hub=v[:,None,:3]+t.bmm(offset,rot.transpose(1,2))
    # Steer rate is perpendicular to the spin axis and drops out of its projection.
    spin=rate+(v[:,None,3:6]*axes).sum(2)
    return t.stack((rate,.12*rate-u,.12*spin-(hub[:,:,:2]*longitudinal).sum(2)),1)

def wheel_labels(dev,names,frames,meta,real_end,latest):
    t=dev.t;answer={n:{} for n in names}
    for k in [5,6]:
        z=[frames[n][k] for n in names];w=[meta[k][n]['wheel'] for n in names]
        h=[f['observation_hash'] for f in z]
        assert h==[meta[k][n]['input'][0] for n in names]
        tp=dev.tensor([f['frame']['qpos'] for f in z]);tv=dev.tensor([f['frame']['qvel'] for f in z])
        assert (tv[:,10:12]==dev.tensor([f['frame']['rear_qvel'] for f in z])).all()
        truth=channels(dev,tp,tv,tv[:,[7,9,10,11]])
        p=dev.tensor([a['q'] for a in w]);v=dev.tensor([a['v'] for a in w])
        estimators=[dev.tensor([a[j] for a in w]) for j in ('before','after','u_after')]
        estimators[-1]=estimators[-1]/.12
        tests=[channels(dev,p,v,b) for b in estimators]
        assert (tests[1][:,1]-dev.tensor([a['slip_after'] for a in w])).abs().max().item()<1e-9
        pack=t.stack([truth,*tests],1).tolist()
        for n,digest,values in zip(names,h,pack,strict=True):answer[n][str(k)]=[digest,*values]
    past=np.load(R/'t1181_visible_state/MAIN5.npy',allow_pickle=False,mmap_mode='r')
    def omega(data):
        return dev.tensor(data).diff(dim=1)[:,0,[8,10,11,12]]*500.
    target=omega([real_end[n] for n in names])
    assert (target-truth[:,0]).abs().max().item()<=1e-9
    y=t.stack([truth[:,0],omega(past[:,99:101]),omega([latest[n][0][99:101] for n in names])],1)
    for n,x in zip(names,y.tolist(),strict=True):answer[n]['next']=x
    return answer

def run():
    out=start('MAIN');dev=Device()
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    fixture=np.zeros((2,13));fixture[:,3]=1;fixture[1,9]=-.25
    test=geometry(dev,fixture,np.array([[.3,-.8],[.3,-.8]]),[.22,.22],model)
    assert test[0,4]<test[0,0] and abs(test[0,4]-test[1,4])>1e-9
    packet={};data={};values={};files={p.parent.name:p for p in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    names=sorted(files);assert len(names)==572
    from t1091_r1_exporter import partition
    assert all(partition(n.split('-V')[0])=='TRAIN' for n in names)
    for k in [5,6]:
        meta=load(P/f'MAIN{k}.json');verify(meta['arrays']);r=meta['findings']
        assert list(r)==names;packet[k]=r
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
    observed=0;cases={};frames={};ends={}
    for j,n in enumerate(reversed(names)):
        if j%16==0:health()
        with gzip.open(files[n],'rt') as stream:logs=[json.loads(line) for idx,line in enumerate(stream) if idx>=499]
        with (files[n].parent/'decisions.jsonl').open('rb') as source:
            frames[n]={i:json.loads(line) for i,line in enumerate(itertools.islice(source,7)) if i in (5,6)}
        assert all(item['k']==i and item['frame']['step']==100*i and
                   item['frame']['qpos']==logs[100*i-500]['qpos'] for i,item in frames[n].items())
        ends[n]=[x['qpos'] for x in logs[99:101]]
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
    wheels=wheel_labels(dev,names,frames,packet,ends,data[5])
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
    prior82=load(R/'t1182_visible_score/MAIN.json')['findings']
    paired={};segments={}
    for n in names:
        end,event,x=cases[n];prev=prior82['rows'][n]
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
    before=dev.tensor([prior82['pairs'][i][1] for i in ids])
    assert (before[:,:6]==new[:,:6]).all()
    lab=dev.tensor([prior[i][4] for i in ids])[:,[0,2]]
    pieces=dev.tensor([prior82['pairs'][i][3]+pairs[i][3] for i in ids])
    vals=dev.t.cat((lab,pieces,new[:,0:1],before[:,7:8],new[:,7:8],before[:,8:9],new[:,8:9]),1)
    signs=(vals.sign()*(vals.abs()>1e-10)).long()
    assert (lab.sum(1)-new[:,3]).abs().max().item()<1.e-9 and vals.shape==(286,11)
    segments={k:[v,s] for k,v,s in zip(ids,vals.tolist(),signs.tolist(),strict=True)}
    finish(out,'MAIN','CUDA_SCORED',physics=0,policy_queries=0,forecast=pin,device=dev.t.cuda.get_device_name(),
           findings=dict(wheels=wheels,paired=paired,segments=segments,pairs=pairs,rows=cases,plans=values,ticks_read=observed))
if __name__=='__main__':run()

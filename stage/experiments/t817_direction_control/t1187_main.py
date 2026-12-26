"""Independent CUDA route, using batched changes of basis and endpoint identities."""
from t1178_control import *
from t1182_main import geometry,Device
import gzip
import numpy as np
import torch as t

def gpu(a):return t.tensor(np.array(a,dtype='f8',copy=True),dtype=t.float64,device='cuda')
def angle(q):
    w,x,y,z=q[...,3:7].unbind(-1)
    return t.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def matrix(a):
    c=a.cos();s=a.sin()
    return t.stack([c,-s,s,c],-1).reshape(*a.shape,2,2)
def rotate(z,a):return (matrix(a)@z.unsqueeze(-1)).squeeze(-1)
def twist(q,yaw):
    c=(yaw*.5).cos();s=(yaw*.5).sin()
    a,b,f,g=q[...,3:7].unbind(-1)
    return t.stack([c*a-s*g,c*b-s*f,c*f+s*b,c*g+s*a],-1)
def local(q,g,people):
    shift=q[:,0,:2];a=-angle(q[:,0])
    pos=rotate(q[:,:,:2]-shift[:,None,:],a[:,None])
    poses=t.cat([pos,q[:,:,2:3],twist(q,a[:,None]),q[:,:,7:]],-1)
    assert angle(poses[:,0]).abs().max().item()<1e-12
    return poses,rotate(g-shift,a),rotate(people-shift[:,None,None,:],a[:,None,None])
def digest(x):
    return dict(shape=list(x.shape),sha256=hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
def motion(label,pred,reward,length):
    true,g,_=label;sim,f,_=pred
    T=t.arange(1,301,device='cuda');I=t.arange(len(true),device='cuda')
    def body(q):
        delta=q[:,:,:2].diff(dim=1)
        angles=angle(q)
        r=matrix(angles[:,:-1])
        assert delta[T<=length[:,None]].norm(dim=-1).max().item()<.02
        return angles,r,(r.transpose(-1,-2)@delta.unsqueeze(-1)).squeeze(-1)
    ar,A,vt=body(true);ap,B,vp=body(sim)
    longitudinal_lateral=.5*(A+B)*(vp-vt).unsqueeze(-2)
    turning=.5*(B-A)@(vt+vp).unsqueeze(-1)
    contribution=t.cat([longitudinal_lateral,turning],-1)
    v=sim[:,:,:2]-true[:,:,:2];yaw=ap-ar
    r=g[:,None,:]-true[:,:,:2];p=f[:,None,:]-sim[:,:,:2]
    dr=r.norm(dim=-1);dp=p.norm(dim=-1)
    u=(r+p)/(dr+dp).unsqueeze(-1)
    terms=[]
    def wrap(a):return t.atan2(a.sin(),a.cos())
    for late in [False,True]:
        boundary=length.clamp_max(100)
        start=boundary if late else t.zeros_like(length)
        end=length if late else boundary
        mask=((T>start[:,None])&(T<=end[:,None]))
        R=(contribution*mask[:,:,None,None]).sum(1)
        dxy=v[I,end]-v[I,start]
        assert (R.sum(-1)-dxy).abs().max().item()<1e-9
        pred_gain=80*(dp[I,start]-dp[I,end])
        real_gain=(mask*reward).sum(-1)
        xyz=80*(u[I,end].unsqueeze(1)@R).squeeze(1)
        shift=u[I,start]-u[I,end]
        offset=-80*(shift*v[I,start]).sum(1)
        goal=80*(shift*(f-g)).sum(1)
        other=80*(dr[I,start]-dr[I,end])-real_gain
        values=t.cat([t.stack([pred_gain,pred_gain-real_gain],1),xyz,t.stack([offset,goal,other],1),
            dxy,wrap(yaw[I,end]-yaw[I,start])[:,None],v[I,end],wrap(yaw[I,end])[:,None]],1)
        assert (values[:,2:8].sum(1)-values[:,1]).abs().max().item()<1e-9
        values[end==start]=0.
        terms.append(values)
    return t.stack(terms,1)

def project(dev,q,p,model):
    ans=[]
    for j in range(0,len(q),32000):
        if j%128000==0:health()
        sub=q[j:j+32000]
        ans.append(geometry(dev,sub,p[j:j+32000],np.full(len(sub),.22),model))
    return np.concatenate(ans)

def run():
    out=start('MAIN');dev=Device()
    base=R/'t1184_wheel_constraint'
    files={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    names=sorted(files);N=len(names)
    assert N==572 and all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in names)
    pre=[];meta=[];pins={}
    for k in (5,6):
        packet=load(base/f'MAIN{k}.json');verify(packet['arrays'])
        m=packet['findings'];assert list(m)==names;meta.append(m)
        z=gpu(np.load(base/f'MAIN{k}.npy',allow_pickle=False))
        origin=z[:,0,:2];a=angle(z[:,0]);h=600-100*k
        target=origin+rotate(gpu([m[n]['goal'] for n in names]),a)
        person=gpu([m[n]['people'] for n in names])
        time=t.arange(h+1,h+301,dtype=t.float64,device='cuda')*.002
        people=person[:,None,:,:2]+time[None,:,None,None]*person[:,None,:,2:]
        coords=origin[:,None,None,:]+rotate(people,a[:,None,None])
        current=local(z[:,h:],target,coords)
        assert current[0].shape==(572,301,13)
        pre.append(current);pins[str(k)]=[digest(a0) for a0 in current]
    mark=out/'CUDA_FRAME.json';put(mark,pins);saved=sha(mark)
    score=load(R/'t1185_wheel_score/MAIN.json')['findings']
    prior=load(R/'t1186_wheel_tail/MAIN.json')['findings']
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    cards=load(C/'REGISTRATION.json')['cards']
    labels=[cards[n.rsplit('-B',1)[0]] for n in names]
    assert all(z['split']=='TRAIN' and z['radius'][:2]==[.22]*2 for z in labels)
    q=np.zeros((N,301,13));gain=np.zeros((N,300));horizons=[];events=[];count=0
    for i,n in enumerate(names):
        if i%32==0:health()
        with gzip.open(files[n],'rb') as fp:
            rows=[json.loads(z) for j,z in enumerate(fp) if j>=599]
        h=len(rows)-1;horizons.append(h);count+=600+h
        assert h>0 and [z['step'] for z in rows]==list(range(600,601+h))
        q[i,:h+1]=[z['qpos'][:13] for z in rows]
        q[i,h+1:]=q[i,h]
        gain[i,:h]=[z['terms'][0] for z in rows[1:]]
        event='none' if not rows[-1]['contact'] else {'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[rows[-1]['contact'][0]]
        events.append(event)
        assert score['rows'][n][:2]==[h+600,event] and rows[1]['entered']==meta[1][n]['actions'][0]
        assert all(meta[j][n]['input'][0]==score['wheels'][n][str(5+j)][0] for j in (0,1))
    assert count==482808 and sum(horizons)==139608
    length=t.tensor(horizons,device='cuda')
    persons=gpu([z['origin'][:2] for z in labels])[:,None]+gpu([z['velocity'][:2] for z in labels])[:,None]*(
        t.arange(601,901,dtype=t.float64,device='cuda')[None,:,None,None]*.002)
    actual=local(gpu(q),gpu([z['goal'] for z in labels]),persons)
    reward=gpu(gain)
    parts=t.stack([motion(actual,x,reward,length) for x in pre],dim=1)
    truth=t.stack([reward[:,:100].sum(1),reward[:,100:].sum(1)],1)
    assert (truth.sum(1)-gpu([prior['arms'][n]['actual'][1] for n in names])).abs().max().item()<1e-9
    expected=gpu([prior['arms'][n]['version'][1]['gains'][2:] for n in names])
    assert (parts[:,:,:,0].sum(2)-expected).abs().max().item()<1e-9
    arms={}
    for i,(n,items,real) in enumerate(zip(names,parts.tolist(),truth.tolist())):
        if horizons[i]<=100:
            for z in items:z[1]=[]
        arms[n]=dict(hist=meta[0][n]['input'][0],steps=horizons[i],event=events[i],truth=real,motion=items,near=[],attr=[[[],[]],[[],[]]])
    # One global lookup per materialized step and role. All indices below refer to the observed prefix.
    mask=t.arange(300,device='cuda')[None,:]<length[:,None]
    tracks=[(p[:,:-1,:][mask],person[mask]) for p,goal,person in [actual]+pre]
    dist=[];ix=np.r_[0,np.cumsum(horizons)]
    ids=[23,29,31,25,27]
    for branch,(body,human) in enumerate(tracks):
        poses=body.repeat_interleave(2,dim=0).cpu().numpy()
        val=project(dev,poses,human.reshape(-1,2).cpu().numpy(),model).reshape(-1,2,5)
        dist.append(val)
        for i,n in enumerate(names):
            r=[]
            for role in (0,1):
                arr=val[ix[i]:ix[i+1],role]
                g=np.min(arr,axis=1);bad=np.flatnonzero(g<=0)
                first=int(bad[0])+1 if len(bad) else 0
                stages=[]
                for off,part in [(0,arr[:100]),(100,arr[100:])]:
                    if not len(part):stages.append([]);continue
                    j,k=divmod(int(np.argmin(part)),5)
                    stages.append([off+j+1,ids[k],float(part[j,k]),ids[int(part[-1].argmin())],float(part[-1].min())])
                r.append([first,stages])
                if branch:
                    last=score['rows'][n][2][str(branch+4)]
                    assert abs(g[-1]-last['last'][role])<=1e-9
                    if branch==2:assert abs(g.min()-last['minimum'][role])<=1e-9 and first==last['first'][role]
            arms[n]['near'].append(r)
    howmany=0
    for v in range(2):
        todo=[]
        for i,n in enumerate(names):
            for role in (0,1):
                for b,seg in enumerate(arms[n]['near'][0][role][1]):
                    arms[n]['attr'][v][role].append([])
                    if seg:
                        for which,j in enumerate([seg[0],min(100,horizons[i]) if b==0 else horizons[i]]):
                            todo.append((i,role,b,which,int(ix[i])+j-1))
        index=[z[4] for z in todo];who=[z[1] for z in todo]
        p0,p1=[tracks[k][0][index] for k in (0,1+v)]
        c0,c1=[tracks[k][1][index,who] for k in (0,1+v)]
        # Enumerate intermediate masks for forward and reverse substitution.
        states=[];people=[]
        for bit in [1,3,7,15,16,24,28,30]:
            z=(p1 if bit&8 else p0).clone()
            z[:,0]=p1[:,0] if bit&1 else p0[:,0];z[:,1]=p1[:,1] if bit&2 else p0[:,1]
            if bool(bit&4)!=bool(bit&8):
                desired=angle(p1 if bit&4 else p0)
                z[:,3:7]=twist(z,desired-angle(z))
            states.append(z);people.append(c1 if bit&16 else c0)
        z=project(dev,t.cat(states).cpu().numpy(),t.cat(people).cpu().numpy(),model)
        selected=z.min(1).reshape(8,len(index)).T
        real=dist[0][index,who];pred=dist[1+v][index,who]
        left=real.min(1);right=pred.min(1)
        fwd=np.diff(np.column_stack((left,selected[:,:4],right)),axis=1)
        rev=np.diff(np.column_stack((left,selected[:,4:],right)),axis=1)[:,::-1]
        assert max(abs(fwd.sum(1)+left-right).max(),abs(rev.sum(1)+left-right).max())<=1e-9
        howmany+=len(z)
        for j,(i,role,b,which,idx) in enumerate(todo):
            a=arms[names[i]];lo=float(left[j]);hi=float(right[j])
            delta=float(a['near'][v+1][role][1][b][2]-hi) if which==0 else 0.
            result=[fwd[j].tolist(),rev[j].tolist(),((fwd[j]+rev[j])/2).tolist(),delta,lo,hi,ids[int(real[j].argmin())],ids[int(pred[j].argmin())]]
            a['attr'][v][role][b].append(result)
    health()
    lookup=dict(zip(names,range(N)))
    keys=sorted(prior['pairs']);endpoints=[]
    for k in keys:
        f,tile,two=k.split(':');a,b=divmod(int(tile),11)
        ns=[f+'-B'+str(1000+44*a+2*b+22*(int(z)//2)+int(z)%2) for z in two]
        assert ns==prior['pairs'][k]['arms'] and arms[ns[0]]['hist']==arms[ns[1]]['hist']
        endpoints.append([lookup[n] for n in ns])
    ab=t.tensor(endpoints,device='cuda');assert ab.unique().numel()==572 and len(keys)==286
    table=t.cat([truth[:,None,:,None].expand(-1,2,-1,-1),parts[:,:,:,:8]],dim=-1)
    difference=table[ab[:,1]]-table[ab[:,0]]
    target=gpu([prior['pairs'][k]['version'][1][5:7] for k in keys])
    assert (difference[:,:,:,2].sum(-1)-target).abs().max().item()<1e-9
    pairs={k:[prior['pairs'][k]['arms'],x] for k,x in zip(keys,difference.tolist())}
    groups=sorted(prior['inter']);idx=dict(zip(keys,range(len(keys))))
    inter=difference[[idx[g+':23'] for g in groups]]-difference[[idx[g+':01'] for g in groups]]
    assert len(groups)==143 and sha(mark)==saved and howmany<=73216
    finish(out,'MAIN','CUDA_MATRIX_ELLIPSE',frame_hash=saved,device=t.cuda.get_device_name(),physics=0,policy_queries=0,
        findings=dict(arms=arms,pairs=pairs,inter=dict(zip(groups,inter.tolist())),ticks=count,steps=sum(horizons),
                      paths=6*sum(horizons),hybrids=howmany))
if __name__=='__main__':run()

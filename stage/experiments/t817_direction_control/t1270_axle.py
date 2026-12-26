"""T1270. Single rear-axle transport on frozen forecasts. No scoring inputs."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
import math,queue,numpy as np
from concurrent.futures import ThreadPoolExecutor
DR=R/'t1260_chord_residual'
SV=R/'t1262_survival_clock'
K=R/'t1268_relative_progress'
L=R/'t1269_rim_velocity'
def cpu(job):
    q,wh,before,g=job
    z=q[:,0]+1j*q[:,1]
    w,x,y,h=q[:,3:7].T
    axis=1-2*(y*y+h*h)+2j*(w*h+x*y)
    axis/=abs(axis)
    left,right=(wh-wh[99]).T.copy()
    left[:100]=0.;right[:100]=0.
    phi=np.r_[0.,(right-left)/540.]
    s=np.r_[0.,(left+right)/2000.]
    rot=np.exp(1j*phi)-1
    axle=z-.3*axis
    common=axis[:-1]*np.diff(s)
    pure=rot[:-1]*np.diff(axle)
    co=common*rot[:-1]
    parts=np.vstack([np.zeros(3),np.column_stack([common,pure,co]).cumsum(0)])
    parts[:,1]+=.3*axis*rot
    change=parts.sum(1)
    u=complex(*g)-z;v=u-change
    norm=abs(u)+abs(v)
    proj=np.divide(u+v,norm,out=np.zeros_like(u),where=norm>0)
    comp=(np.conj(proj[:,None])*parts).real
    d=-np.diff(abs(u));new=-np.diff(abs(v))
    c=d.clip(-.02,.02);t=new.clip(-.02,.02)
    slope=np.divide(t-c,new-d,out=(abs(d)<.02).astype(float),where=new!=d)
    attr=np.diff(comp,axis=0)*(slope*80*before)[:,None]
    buf=np.column_stack([change[1:].real,change[1:].imag,phi[1:],t*80*before,attr])
    ends=np.column_stack([parts[100::100].real,parts[100::100].imag])
    assert np.max(abs(attr.sum(1)-(t-c)*80*before))<=1e-9
    return buf,ends,math.fsum(c*80*before)
def tensor(jobs,device):
    import torch as t
    def cast(v):return t.as_tensor(np.stack(v),dtype=t.float64,device=device)
    q,w,before,g=map(cast,zip(*jobs))
    def roll(v,angle):
        x,y=v.unbind(-1);a=angle.cos();b=angle.sin()
        return t.stack([x*a-y*b,x*b+y*a],-1)
    def prefix(v):return t.cat([t.zeros_like(v[:,:1]),v.cumsum(1)],1)
    a,b,c,d=q[:,:,3:7].unbind(2)
    theta=t.atan2(2*(a*d+b*c),1-2*(c.square()+d.square()))
    axis=t.stack([theta.cos(),theta.sin()],2);z=q[:,:,:2]
    dw=w.diff(dim=1,prepend=w[:,:1]);dw[:,:100]=0
    left,right=dw.unbind(2);ds=(left+right)*.0005
    angle=prefix((right-left)/540.)
    rear=z-.3*axis;da=rear.diff(dim=1)
    step=axis[:,:-1]*ds.unsqueeze(2)
    front=.3*roll(axis,angle)
    new=rear[:,:1]+prefix(roll(da+step,angle[:,:-1]))+front
    # Direct propagation above. Decompose its difference independently below.
    common=prefix(step)
    turn=prefix(roll(da,angle[:,:-1])-da)+front-.3*axis
    cross=prefix(roll(step,angle[:,:-1])-step)
    parts=t.stack([common,turn,cross],2)
    delta=new-z;delta[:,:101]=0.;new[:,:101]=z[:,:101]
    assert float(abs(parts.sum(2)-delta).max())<1e-9
    p=g[:,None]-z;r=g[:,None]-new
    u=p.norm(dim=2);v=r.norm(dim=2);den=u+v
    proj=(p+r)/t.where(den==0,1.,den).unsqueeze(2)
    dist=(parts*proj.unsqueeze(2)).sum(3)
    old=u[:,:-1]-u[:,1:];cur=v[:,:-1]-v[:,1:]
    clip=old.clamp(-.02,.02);res=cur.clamp(-.02,.02)
    f=t.where(cur==old,(old.abs()<.02).double(),(res-clip)/(cur-old))
    attr=dist.diff(dim=1)*(80*before*f).unsqueeze(2)
    out=t.cat([delta[:,1:],angle[:,1:,None],(80*before*res).unsqueeze(2),attr],2)
    ends=parts[:,100::100].transpose(2,3).flatten(2)
    assert float(abs(attr.sum(2)-80*before*(res-clip)).max())<1e-9
    return list(zip(out.cpu().numpy(),ends.cpu().numpy(),(80*clip*before).sum(1).tolist()))
def fixture():
    jobs=[]
    for i in range(3):
        q=np.zeros((201,13));q[:,3]=1.
        w=np.zeros((200,2));w[100:]=np.array([[0.,0.],[1.,1.],[-2.7,2.7]][i])
        goal=np.array([[0.,0.],[1.,0.],[0.,1.]][i])
        jobs.append((q,w,np.ones(200),goal))
    a=list(map(cpu,jobs));b=tensor(jobs,'cpu')
    tgt=[[0,0,0],[.001,0,0],[.3*(math.cos(.01)-1),.3*math.sin(.01),.01]]
    for i,((u,v,l),(x,y,h)) in enumerate(zip(a,b)):
        assert max(abs(u-x).max(),abs(v-y).max(),abs(l-h),abs(u[-1,:3]-tgt[i]).max())<1e-9
        assert not u[:100].any()
    return [j[0][-1].tolist() for j in a]
def pre(src,out,tag):
    cold=tag=='FORECAST';files={};meta=[]
    for base in (DR,SV,K,L):
        path=base/(tag+'.json');v=load(path);assert not v['labels_read']
        files[rel(path)]=sha(path);files.update(v.get('arrays',{}));meta.append(v)
    verify(files)
    d,e,k,l=meta;k=k['data'];l=l['data']
    def arr(p):return np.load(p,mmap_mode='r',allow_pickle=False)
    dt=arr(DR/(tag+'_TRACE.npy'));s=arr(SV/(tag+'_SURVIVAL.npy'));w=arr(L/(tag+'_DELTA.npy'))
    assert len(dt)==len(s)==len(w)==738400
    names=sorted(k['arms']);assert len(names)==610 and names==sorted(l['arms'])
    pos=0
    for n in names:
        a=d['records'][n];b=l['arms'][n]
        assert pos==a['start']==e['arms'][n]['start']==b['start']
        assert a['k']==b['k']==src['tasks'][n][0] and a['length']==b['length']==100*(18-a['k'])
        pos+=a['length']
    assert pos==len(w)
    def raw(n):
        r=d['records'][n];i=r['start'];j=i+r['length']
        return np.vstack([dt[i:j,:13],r['last']]),w[i:j,2:4],np.r_[1.,s[i:j-1]],np.array(k['arms'][n]['goal'])/1000
    outputs={}
    if cold:
        cores=queue.SimpleQueue()
        for c in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(c)
        def bind():os.sched_setaffinity(0,{cores.get()})
        def cook(n):return cpu(raw(n))
        with ThreadPoolExecutor(14,initializer=bind) as pool:
            for i in range(0,len(names),98):
                resource(out);ns=names[i:i+98];outputs.update(zip(ns,pool.map(cook,ns),strict=True))
    else:
        for length in (1200,1300):
            ns=[n for n in names if l['arms'][n]['length']==length]
            for i in range(0,len(ns),48):
                resource(out);batch=ns[i:i+48]
                outputs.update(zip(batch,tensor([raw(n) for n in batch],'cuda'),strict=True))
    buf=np.empty((pos,7));arms={}
    for n in names:
        b=l['arms'][n];q=k['arms'][n];i=b['start'];j=i+b['length']
        z,ends,orig=outputs.pop(n);buf[i:j]=z
        assert abs(orig-q['ten'][0])<=1e-9 and not z[:100,:3].any()
        assert np.max(abs(ends.reshape(-1,2,3).sum(2)-z[99::100,:2]))<=1e-9
        ten=q['ten'].copy();ten[0]=math.fsum(z[:,3]) if cold else float(z[:,3].sum())
        attr=[math.fsum(v) for v in z[:,4:].T] if cold else z[:,4:].sum(0).tolist()
        assert abs(sum(attr)-ten[0]+orig)<=1e-9 and ten[1:]==b['ten'][1:]
        arms[n]=dict(ten=ten,G=math.fsum(ten),parts=attr,change=(1000*z[99::100,:3]).tolist(),
             factors=(1000*ends).tolist(),L_mm=(w[i+99:j:100,4]*1000).tolist(),start=i,length=j-i)
    groups={}
    for field,prior in k['groups'].items():
        g=groups[field]={}
        for key,v in prior.items():
            ns=v['names'];r=g[key]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            def diff(col):
                vals=[arms[n][col] for n in ns]
                if cold:
                    co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                    return [math.fsum(c*x for c,x in zip(co,a)) for a in zip(*vals)]
                a=np.array(vals)
                return ((a[1]-a[0]) if len(ns)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
            ten=diff('ten');parts=diff('parts');V=math.fsum(ten)
            assert abs(V-v['K']-math.fsum(parts))<1e-9
            r.update(ten=ten,V=V,parts=parts)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),labels_read=False,
          forecast_steps=pos,columns='dx_m dy_m dpsi_rad V_progress V_minus_K_common turn coupling',
          endpoints='dx dy dpsi (mm mm mrad), factors common turn coupling x then y in mm')

"""Single offline readout J. No scored inputs, physical state replay or queries."""
from t1178_control import *
from t1240_response import resource
import numpy as np, math, queue
from concurrent.futures import ThreadPoolExecutor
P=R/'t1252_scan_clock'
DR=R/'t1260_chord_residual'
IR=R/'t1259_inertia_projection'
F=R/'t1264_motion_return'
H=R/'t1265_carry_near'
def cold_one(item):
    d,i,dg,ig,goal,cmd=item
    m=len(dg)
    # Before first contact the admissible common interpolation coordinate
    # is an interval. Its length and first moment determine the two weights.
    lo=0.;hi=1.;w=np.zeros((m,2))
    for j,(x,y) in enumerate(zip(dg.tolist(),ig.tolist())):
        if hi<=lo:break
        w[j]=(hi-lo,(hi-lo)*(hi+lo)*.5)
        for l,r in zip(x,y):
            if l<=0 and r<=0:hi=lo;break
            if l<=0:lo=max(lo,l/(l-r))
            if r<=0:hi=min(hi,l/(l-r))
    def point(q,shift):
        g=complex(*goal)-(q[:,0]+1j*q[:,1])+shift
        dist=np.abs(g);a,b,c,e=q[1:,3:7].T
        axis=1-2*(c*c+e*e)+2j*(a*e+b*c)
        align=((g[1:]*np.conj(axis/np.abs(axis))).real/np.maximum(dist[1:],1e-15)).clip(0.,None)
        drive=np.repeat(np.array(cmd,dtype=np.float32)[:,0].astype(float),100)
        dd=dist[:-1]-dist[1:]
        return np.column_stack((80*dd.clip(-.02,.02),.03*(.5+.5*drive)**2*align,-.005*dist[1:])),dd
    carry=np.r_[0.,np.repeat(i[:-1:100,0]-d[:-1:100,0],100)]
    base,_=point(d,0.)
    inertial,_=point(i,0.)
    corrected,dd=point(i,carry)
    adj=w[:,1:2]*(corrected-inertial)
    p=w[:,0]*base[:,0]+w[:,1]*(inertial[:,0]-base[:,0])
    return np.column_stack((adj,p,carry[1:],dd))
def tensor(batch,device):
    import torch as t
    def cast(u):return t.as_tensor(np.stack(u),device=device,dtype=t.float64)
    d,i,x,y,g,cmd=map(cast,zip(*batch))
    size,L,_=x.shape
    dx=y-x;cut=-x/t.where(dx==0,1.,dx)
    # Inclusive pre-step weights are cumulative extrema shifted by one.
    l=t.where(dx>0,cut,((dx==0)&(x<=0)).double()).amax(-1).clamp(0,1).cummax(1).values
    h=t.where(dx<0,cut,1.).amin(-1).clamp(0,1).cummin(1).values
    l=t.nn.functional.pad(l[:,:-1],(1,0),value=0.)
    h=t.nn.functional.pad(h[:,:-1],(1,0),value=1.)
    surv=(h-l).relu();moment=.5*(h.square()-l.square()).relu()
    start=t.arange(L,device=device)//100
    a=(i[:,start*100,0]-d[:,start*100,0])
    j=i.clone();j[:,1:,0]-=a
    u=cmd[:,start,0].float().double()
    def terms(q):
        w,b,c,z=q[:,1:,3:7].unbind(-1)
        psi=t.atan2(2*(w*z+b*c),1-2*(c.square()+z.square()))
        r=g[:,None,:]-q[:,:,:2]
        dist=t.linalg.vector_norm(r,dim=2)
        gain=(r[:,1:,0]*psi.cos()+r[:,1:,1]*psi.sin())/dist[:,1:].clamp_min(1e-15)
        dd=-t.diff(dist,dim=1)
        return t.stack((80*dd.clamp(-.02,.02),.0075*(1+u).square()*gain.relu(),-.005*dist[:,1:]),2),dd
    od,_=terms(d);oi,_=terms(i);oj,step=terms(j)
    p=(surv-moment)*od[:,:,0]+moment*oi[:,:,0]
    ans=t.cat(((oj-oi)*moment[:,:,None],t.stack((p,a,step),2)),2)
    assert t.isfinite(ans).all()
    return ans.cpu().numpy()
def fixture():
    examples=[]
    for j in range(3):
        d=np.zeros((201,13));d[:,3]=1.;i=d.copy()
        u=np.ones((200,2));v=u.copy()
        if j:i[:,0]=np.arange(201)*.0003
        if j==2:v[99,1]=-1.
        raw=(d,i,u,v,[1.,0.],[[0.,0.],[0.,0.]])
        a=cold_one(raw);b=tensor([raw],'cpu')[0]
        assert np.max(abs(a-b))<1e-9 and not a[:100,:3].any()
        if j==0:assert not a[:,:3].any()
        else:
            assert abs(a[100,4]-.03)<1e-12 and abs(a[100,5]+.0297)<1e-12
            assert abs(a[100,0]+80*.0203*(.5 if j==1 else .125))<1e-10
        examples.append(a[100].tolist())
    return examples
def paired(tab,ns,cold):
    if cold:
        coeff=[1,-1,-1,1] if len(ns)==4 else [-1,1]
        return [math.fsum(a*w for a,w in zip(col,coeff)) for col in zip(*(tab[n]['ten'] for n in ns))]
    z=np.stack([tab[n]['ten'] for n in ns])
    return (z[1]-z[0] if len(z)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
def pre(src,out,tag):
    cold=tag=='FORECAST';metas=[];files={}
    for base in (P,DR,IR,F,H):
        p=base/(tag+'.json');v=load(p)
        assert not v['labels_read'];files[rel(p)]=sha(p);files.update(v['arrays']);metas.append(v)
    verify(files)
    p,d,i,f,h=metas
    dt,it=[np.load(root/(tag+'_TRACE.npy'),allow_pickle=False,mmap_mode='r') for root in (DR,IR)]
    flow=np.load(F/(tag+'_FLOW.npy'),allow_pickle=False,mmap_mode='r')
    assert flow.shape==(738400,6)
    jobs={};z={};s=0
    for n,(k,folder) in sorted(src['tasks'].items()):
        b,r,u=[v['records'][n] for v in (p,d,i)]
        v=f['arms'][n];g=h['arms'][n]
        assert r['valid']==u['valid']==v['valid']==g['valid']==b['valid']
        if not v['valid']:continue
        assert r['ids']==u['ids']==b['ids'] and k==r['k']==u['k']==g['k']==v['k']
        L=r['length']
        assert s==r['start']==u['start']==g['start']==v['start'] and L==u['length']==100*len(b['actions'])==(18-k)*100
        assert np.max(np.abs(np.asarray(v['ten'])[[0,1,2,3,4,5,7,8,9]]-np.asarray(g['ten'])[[0,1,2,3,4,5,7,8,9]]))<=1e-9
        jobs[n]=(s,L,r['last'],u['last'],v['goal'],b['actions']);s+=L
    assert s==len(flow) and len(jobs)==610
    def raw(n):
        r,L,ld,li,goal,cmd=jobs[n]
        a=dt[r:r+L];b=it[r:r+L]
        return (np.vstack((a[:,:13],ld)),np.vstack((b[:,:13],li)),a[:,13:15],b[:,13:15],goal,cmd)
    if cold:
        q=queue.SimpleQueue()
        for cpu in (8,9,10,11,12,13,15,24,25,26,27,28,29,31):q.put(cpu)
        def bind():os.sched_setaffinity(0,{q.get()})
        def run(n):return cold_one(raw(n))
        with ThreadPoolExecutor(14,initializer=bind) as pool:
            for L in (1200,1300):
                keys=[n for n,v in jobs.items() if v[1]==L]
                for k in range(0,len(keys),112):
                    resource(out);ns=keys[k:k+112];z.update(zip(ns,pool.map(run,ns)))
    else:
        for L in (1200,1300):
            names=[n for n,v in jobs.items() if v[1]==L]
            for k in range(0,len(names),64):
                resource(out);ns=names[k:k+64];arr=tensor([raw(n) for n in ns],'cuda')
                z.update(zip(ns,arr))
    arms={};buf=np.empty((s,6));progress_error=0.
    for n,(start,L,*_) in jobs.items():
        v=h['arms'][n];a=z[n];buf[start:start+L]=a
        progress_error=max(progress_error,float(np.max(abs(a[:,3]-flow[start:start+L,4]))))
        assert abs(a[:100,:3]).max()<=1e-9 and progress_error<=1e-9
        sums=[math.fsum(col) for col in a[:,:3].T] if cold else a[:,:3].sum(0).tolist()
        ten=v['ten'].copy()
        for j in range(3):ten[j]+=sums[j]
        boundary=np.arange(L)%100==0;boundary[0]=False
        jumps=np.diff(np.r_[0.,a[:,4]])
        assert np.max(abs(jumps[~boundary]))<=1.e-9
        clipped=abs(a[:,5])>.02+1e-10
        arms[n]=dict(start=start,length=L,ten=ten,G=math.fsum(ten),change=sums,
          edge=math.fsum(a[boundary,0]),within=math.fsum(a[~boundary,0]),
          reset_mm=float(np.max(abs(jumps))*1000),clips=int(clipped.sum()),edge_clips=int(clipped[boundary].sum()))
        assert abs(arms[n]['G']-v['G']-sum(sums))<1e-9
    groups={}
    for key,source in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        group=groups[key]={}
        for k,old in h['groups'][source].items():
            ns=old['names'];rec=group[k]=dict(names=ns,valid=old['valid'])
            if old['valid']:
                ten=paired(arms,ns,cold)
                rec.update(ten=ten,G=math.fsum(ten))
    path=out/(tag+'_DELTA.npy')
    with path.open('xb') as stream:np.save(stream,buf,allow_pickle=False)
    assert np.isfinite(buf).all() and np.array_equal(buf,np.load(path,mmap_mode='r',allow_pickle=False))
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays={rel(path):sha(path)},
        columns=['d_progress','d_heading','d_distance','F_progress','carry_m','raw_distance_decrease_m'],
        progress_error=progress_error,forecast_steps=s,labels_read=False)

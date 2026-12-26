"""T1272. Two missing cells from frozen same-fork predictions. No outcome access."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from t1270_axle import cpu as complex_axle, tensor as tensor_axle
import math,queue,numpy as np
from concurrent.futures import ThreadPoolExecutor
DR=R/'t1260_chord_residual'
IR=R/'t1259_inertia_projection'
SV=R/'t1262_survival_clock'
F=R/'t1264_motion_return'
K=R/'t1268_relative_progress'
V=R/'t1270_rear_axle'
W=R/'t1271_drive_impulse'
def cpu(job):
    d,wh,before,goal,ip=job
    x,_,base=complex_axle((d,wh,before,goal))
    z=d[:,0]+1j*d[:,1]
    track=ip[:,0]+1j*ip[:,1]
    b=z.copy();b[101:]=z[100]+(track[101:]-track[100])
    dist=np.abs(complex(*goal)-b)
    progress=80*np.clip(-np.diff(dist),-.02,.02)*before
    dx=b[1:]-z[1:]
    return np.column_stack((x[:,:2],dx.real,dx.imag,x[:,3],progress)),base
def tensor(jobs,device):
    import torch as t
    x=tensor_axle([r[:4] for r in jobs],device)
    def cast(arr):return t.as_tensor(np.stack(arr),device=device,dtype=t.float64)
    d,_,before,goal,ip=zip(*jobs)
    z=cast(d)[:,:,:2];i=cast(ip)
    steps=i.diff(dim=1);steps[:,:100]=z.diff(dim=1)[:,:100]
    pos=t.cat([z[:,:1],z[:,:1]+steps.cumsum(dim=1)],1)
    assert float(abs(pos[:,:101]-z[:,:101]).max())<1e-9
    pos[:,:101]=z[:,:101]
    dist=(cast(goal)[:,None,:]-pos).norm(dim=2)
    progress=80*cast(before)*(dist[:,:-1]-dist[:,1:]).clamp(-.02,.02)
    db=(pos[:,1:]-z[:,1:]).cpu().numpy();p=progress.cpu().numpy()
    return [(np.column_stack([a[:,:2],b,a[:,3],r]),base) for (a,_,base),b,r in zip(x,db,p,strict=True)]
def fixture():
    jobs=[]
    for i in range(3):
        d=np.zeros((201,13));d[:,3]=1.
        wh=np.zeros((200,2));ip=np.zeros((201,2))
        g=np.array([1.,0.]);s=np.ones(200)
        if i==1:
            ip[:101,0]=np.linspace(0.,.4,101)
            ip[101:,0]=.401;wh[100:]=[1.,1.]
        if i==2:
            wh[100:]=[-2.7,2.7];ip[101:,0]=.04;s[100:]=.25
        jobs.append((d,wh,s,g,ip))
    cold=list(map(cpu,jobs));main=tensor(jobs,'cpu')
    ans=[]
    for j,((u,k),(w,l)) in enumerate(zip(cold,main)):
        assert max(abs(u-w).max(),abs(k-l))<1e-9 and not u[:100].any()
        assert abs(u[:,5].sum()-[0.,.08,.4][j])<1e-9
        assert abs(u[-1,0]-[0.,.001,.3*(math.cos(.01)-1)][j])<1e-9
        ans.append(u[100].tolist())
    return ans
def design(y,cold):
    # V external, then the four cells K/X/B/W. Signed effects are never applied as weights.
    if cold:
        v,k,x,b,w=y
        a=x-k;c=w-b;r=b-k;s=w-x
        z=[a,c,r,s,c-a,.5*(a+c),.5*(r+s),x-v,w-x,k-v,b-k,w-b]
    else:
        mat=np.array([[0,-1,1,0,0],[0,0,0,-1,1],[0,-1,0,1,0],[0,0,-1,0,1],
                 [0,1,-1,-1,1],[0,-.5,.5,-.5,.5],[0,-.5,-.5,.5,.5],
                 [-1,0,1,0,0],[0,0,-1,0,1],[-1,1,0,0,0],[0,-1,0,1,0],[0,0,0,-1,1]])
        z=(mat@np.asarray(y)).tolist()
    assert max(abs(z[5]+z[6]-y[4]+y[1]),abs(sum(z[7:9])-y[4]+y[0]),abs(sum(z[9:])-y[4]+y[0]))<=1e-9
    return z
def package(beats,rest,cold):
    progress=[math.fsum(a) for a in zip(*beats)] if cold else np.sum(beats,axis=0).tolist()
    totals=[rest+x for x in progress]
    eff=design(totals,cold);bybeat=[design(row,cold) for row in beats]
    assert max(map(abs,bybeat[0]))<1e-9
    assert np.max(abs(np.sum(bybeat,axis=0)-eff))<1e-9
    return dict(progress=progress,other=rest,Q=totals,effects=eff,per_beat=bybeat,beat_progress=beats)
def pre(src,out,tag):
    cold=tag=='FORECAST';files={};meta=[]
    for base in (DR,IR,SV,F,K,V,W):
        path=base/(tag+'.json');v=load(path);assert not v['labels_read']
        files[rel(path)]=sha(path);files.update(v.get('arrays',{}));meta.append(v)
    verify(files)
    d,inertia,e,f,k,v,w=meta;k=k['data'];v=v['data'];w=w['data']
    def arr(folder,key):return np.load(folder/(tag+key+'.npy'),mmap_mode='r',allow_pickle=False)
    dt=arr(DR,'_TRACE');it=arr(IR,'_TRACE');s=arr(SV,'_SURVIVAL')
    fk=arr(F,'_FLOW');vf=arr(V,'_DELTA');wf=arr(W,'_DELTA')
    assert len(dt)==len(it)==len(s)==len(fk)==len(vf)==len(wf)==738400
    names=sorted(k['arms']);assert len(names)==610 and names==sorted(v['arms'])==sorted(w['arms'])
    pos=0
    for n in names:
        a,b=d['records'][n],inertia['records'][n]
        assert a['ids']==b['ids'] and a['k']==b['k']==src['tasks'][n][0]
        assert a['length']==b['length']==100*(18-a['k'])
        assert pos==a['start']==b['start']==e['arms'][n]['start']==f['arms'][n]['start']==w['arms'][n]['start']==v['arms'][n]['start']
        pos+=a['length']
    assert pos==738400
    def raw(n):
        a=d['records'][n];j=a['start'];end=j+a['length']
        q=np.vstack([dt[j:end,:13],a['last']])
        ip=np.vstack([it[j:end,:2],inertia['records'][n]['last'][:2]])
        return q,wf[j:end,:2],np.r_[1.,s[j:end-1]],np.array(k['arms'][n]['goal'])/1000,ip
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
            ns=[n for n in names if w['arms'][n]['length']==length]
            for i in range(0,len(ns),48):
                resource(out);batch=ns[i:i+48]
                outputs.update(zip(batch,tensor([raw(n) for n in batch],'cuda'),strict=True))
    buf=np.empty((pos,6));arms={}
    for n in names:
        a=d['records'][n];j=a['start'];end=j+a['length'];z,base=outputs.pop(n)
        buf[j:end]=z
        assert not z[:100,:4].any()
        parts=np.column_stack((vf[j:end,3],fk[j:end,2],z[:,4],z[:,5],wf[j:end,7]))
        assert abs(base-k['arms'][n]['ten'][0])<1e-9
        if cold:beats=[[math.fsum(c) for c in row.T] for row in parts.reshape(-1,100,5)]
        else:beats=parts.reshape(-1,100,5).sum(1).tolist()
        prev=k['arms'][n];q=package(beats,math.fsum(prev['ten'][1:]),cold)
        for idx,source in [(0,v),(1,k),(4,w)]:
            prior=source['arms'][n]
            assert abs(q['Q'][idx]-prior['G'])<1e-9 and max(abs(a-b) for a,b in zip(prev['ten'][1:],prior['ten'][1:]))<1e-9
        arms[n]=dict(start=j,length=end-j,**q)
    groups={}
    for field,prior in k['groups'].items():
        g=groups[field]={}
        for key,p in prior.items():
            ns=p['names'];r=g[key]=dict(names=ns,valid=p['valid'])
            if not p['valid']:continue
            rows=[arms[n] for n in ns];assert len({a['length'] for a in rows})==1
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                def contrast(x):return math.fsum(c*y for c,y in zip(co,x))
                beats=[[contrast(col) for col in zip(*row)] for row in zip(*(a['beat_progress'] for a in rows))]
                other=contrast([a['other'] for a in rows])
            else:
                def contrast(x):
                    u=np.asarray(x);return (u[1]-u[0]) if len(u)==2 else (u[3]-u[2])-(u[1]-u[0])
                beats=contrast([a['beat_progress'] for a in rows]).tolist()
                other=float(contrast([a['other'] for a in rows]))
            r.update(package(beats,other,cold))
            for idx,source,letter in [(0,v,'V'),(1,k,'K'),(4,w,'W')]:
                old=source['groups'][field][key]
                assert ns==old['names'] and abs(r['Q'][idx]-old[letter])<=1e-9
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
        columns='X_minus_D_xy_m B_minus_D_xy_m progress_X progress_B',
        cells='V K X B W',effects='X-K W-B B-K W-X W-B-X+K state_avg readout_avg X-V W-X K-V B-K W-B',
        labels_read=False,forecast_steps=pos,new_cells=2)

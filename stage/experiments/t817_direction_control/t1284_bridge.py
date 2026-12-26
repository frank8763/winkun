"""T1284 continuous endpoint constraint. No native observation or scoring log."""
from t1178_control import *
from t1283_rays import frozen,scene,PRE,scan_cold,scan_main,save,resource
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
R0=R/'t1279_carry_contrast'
COL='x D_x survival P_raw near_raw P near axial_mm removed_m progress_unclipped_m'
def bridge(x,d,cold):
    if cold:
        z=(x-d)[99::100]
        alpha=np.arange(1.,101.)/100.
        bias=np.r_[0.,z[:-1]][:,None]*(1-alpha)+z[:,None]*alpha
        return x-bias.ravel()
    dd=np.diff(np.r_[0.,x-d]).reshape(-1,100).mean(1)
    return np.cumsum(np.diff(np.r_[0.,x])-np.repeat(dd,100))
def fixture():
    t=np.arange(1.,201.);d=t*.0009
    ans=[]
    for x in [d,d+t*.00001,d+np.sin(t*np.pi/100)*.001,d+abs(t-100)*.00001-.001]:
        a=bridge(x,d,True);b=bridge(x,d,False)
        assert max(abs(a-b).max(),abs(a[99::100]-d[99::100]).max())<1e-10
        y=np.r_[0.,x-a]
        assert max(abs(np.diff(y[i:i+101],2)).max() for i in [0,100])<1e-10
        ans.append(a[[49,99,100,149,199]].tolist())
    assert abs(ans[2][0]-d[49]-.001)<1e-10 and abs(ans[3][2]-d[100])<1e-10
    return ans
def cold_values(job):
    z,d,goal,s=job
    x=bridge(z[:,0],d,True);u=z.copy();u[:,0]=x
    v=np.r_[0j,x+1j*z[:,1]]
    dp=-np.diff(abs(complex(*goal)-v))
    n=scan_cold(u)[:,6]
    dx=1000*(np.diff(v)*np.exp(-1j*np.r_[0.,z[:-1,2]])).real
    p=80*dp.clip(-.02,.02)
    return np.column_stack((x,d,s,p,n,p*s,n*s,dx,z[:,0]-x,dp))
def main_values(jobs):
    import torch as t
    def gpu(vals):return t.as_tensor(np.stack(vals),dtype=t.float64,device='cuda')
    z,d,goal,s=map(gpu,zip(*jobs))
    b,L=d.shape
    o=z[:,:,0];zero=o.new_zeros((b,1))
    step=t.diff(o,dim=1,prepend=zero)
    delta=t.diff(o-d,dim=1,prepend=zero).reshape(b,-1,100).mean(2)
    x=(step-delta.repeat_interleave(100,dim=1)).cumsum(1)
    v=t.stack([x,z[:,:,1]],-1);pt=t.cat([v.new_zeros((b,1,2)),v],1)
    dp=-(goal[:,None,:]-pt).norm(dim=2).diff(dim=1)
    th=t.cat([zero,z[:,:-1,2]],1)
    dx=1000*(pt.diff(dim=1)*t.stack((th.cos(),th.sin()),2)).sum(2)
    u=z.clone();u[:,:,0]=x
    n=t.as_tensor(scan_main(u.reshape(-1,7))[:,6],device='cuda').reshape(b,L)
    p=80*dp.clamp(-.02,.02)
    return t.stack((x,d,s,p,n,p*s,n*s,dx,o-x,dp),2).cpu().numpy()
def pre(src,out,tag):
    cold=tag=='FORECAST'
    files,arms,people,raw=frozen(tag)
    meta=load(PRE/(tag+'.json'))['data'];f=R0/(tag+'.json');r=load(f)
    assert not r['labels_read'];files[rel(f)]=sha(f);files.update(r['arrays']);verify(files)
    coord=np.load(R0/(tag+'_DELTA.npy'),mmap_mode='r')
    buf=np.empty((738400,10));result={};clip=changed=0
    def span(n):
        i=arms[n]['start'];return slice(i,i+arms[n]['length'])
    def read(n):
        sl=span(n);v=coord[sl]
        assert src['tasks'][n][0]==arms[n]['k'] and r['data']['arms'][n]['start']==sl.start
        z=scene(n,cold,arms,people,raw)
        d=v[:,0]-(v[:,3]+v[:,4])*.001 if cold else z[:,0]-(raw[sl,14]+v[:,3]+v[:,4])/1000
        assert np.max(abs(d-v[:,0]+(v[:,3]+v[:,4])*.001))<1e-9
        return z,d,arms[n]['goal'],raw[sl,6]
    cores=queue.SimpleQueue()
    for core in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(core)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for L in [1200,1300]:
            ns=sorted(n for n in arms if arms[n]['length']==L)
            for i in range(0,len(ns),14):
                resource(out);keys=ns[i:i+14];jobs=list(pool.map(read,keys))
                vals=pool.map(cold_values,jobs) if cold else main_values(jobs)
                for n,job,x in zip(keys,jobs,vals,strict=True):
                    z,d,g,s=job
                    assert abs(x[99::100,0]-d[99::100]).max()<1e-9
                    assert abs(np.ptp(np.diff(np.r_[0.,x[:,8]]).reshape(-1,100),axis=1)).max()<1e-9
                    dist=np.linalg.norm(np.vstack([[0.,0.],np.column_stack([d[99::100],z[99::100,1]])])-g,axis=1)
                    assert np.max(abs(x[:,9].reshape(-1,100).sum(1)+np.diff(dist)))<1e-9
                    clip+=int(np.sum(abs(x[:,9])>.02));changed+=int(np.sum(np.ptp(s.reshape(-1,100),axis=1)>1e-10))
                    buf[span(n)]=x;v=arms[n];q=v['ten'].copy()
                    q[0],q[6]=[math.fsum(h) if cold else float(h.sum()) for h in x[:,5:7].T]
                    result[n]=dict(start=v['start'],length=L,ten=q,G=math.fsum(q),ids=v['ids'])
    assert len(result)==610 and sum(v['length'] for v in result.values())==len(buf)
    groups={}
    for f,rows in meta['groups'].items():
        g=groups[f]={}
        for key,w in rows.items():
            ns=w['names'];h=g[key]=dict(names=ns,valid=w['valid'])
            if not w['valid']:continue
            t=[result[n]['ten'] for n in ns];co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            if cold:v=[math.fsum(a*b for a,b in zip(co,c)) for c in zip(*t)]
            else:v=(np.array(co)@np.array(t)).tolist()
            assert max(abs(v[j]-w['ten'][j]) for j in range(10) if j not in (0,6))<=1e-9
            h.update(ten=v,G=math.fsum(v),O=w['O'])
    return dict(inputs=files,arrays=save(out,tag+'_BRIDGE',buf),data=dict(arms=result,groups=groups,clipped=clip,variable_weight_beats=changed),
                columns=COL,forecast_steps=len(buf),labels_read=False,internal_steps=0)

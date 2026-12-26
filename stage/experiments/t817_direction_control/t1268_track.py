"""Continuous progress, from sealed forecasts only. Distance in mm at fork frame."""
from t1178_control import *
from t1240_response import resource
from concurrent.futures import ThreadPoolExecutor
import math,numpy as np,queue
P=R/'t1252_scan_clock'
DR=R/'t1260_chord_residual'
IR=R/'t1259_inertia_projection'
E0=R/'t1262_survival_clock'
F=R/'t1264_motion_return'
H=R/'t1265_carry_near'
def cold_track(item):
    d,i,cmd,p=item
    w,x,y,z=i[:-1,3:7].T
    axis=(1-2*(y*y+z*z))+2j*(w*z+x*y)
    shift=np.diff(i[:,0]+1j*i[:,1])
    inc=1000*(shift*np.conj(axis/np.abs(axis))).real
    body=[math.fsum(inc[:j]) for j in range(100,len(d),100)]
    wheels=120*(i[100::100,11:13]-i[0,11:13])
    nominal=[]
    for drive,steer in np.asarray(cmd,dtype='f4').tolist():
        beta=.9*math.tan(steer*math.radians(25))
        nominal.append([30*(1+drive)**2*(1-beta),30*(1+drive)**2*(1+beta)])
    prog=[math.fsum(p[:j]) for j in range(100,len(d),100)]
    return np.column_stack((1000*d[100::100,:2],1000*i[100::100,:2],body,wheels,np.cumsum(nominal,0),prog))
def gpu_track(batch,device):
    import torch as t
    def cast(col):return t.as_tensor(np.stack(col),dtype=t.float64,device=device)
    d,i,cmd,p=map(cast,zip(*batch))
    w,x,y,z=i[:,:-1,3:7].unbind(2)
    psi=t.atan2(2*(w*z+x*y),1-2*(z.square()+y.square()))
    dx,dy=t.diff(i[:,:,:2],dim=1).unbind(2)
    b=(dx*psi.cos()+dy*psi.sin()).cumsum(1)[:,99::100]*1000
    wheel=t.diff(i[:,:,11:13],dim=1).cumsum(1)[:,99::100]*120
    a,steer=cmd.float().double().unbind(2)
    v=5*((1+a)/2).square();bias=v*t.tan(steer*math.pi*25/180)*.27/.3
    nom=t.stack([v-bias,v+bias],2).clamp(-20.,20.).cumsum(1)*24
    prog=p.reshape(len(batch),-1,100).sum(2).cumsum(1)
    out=t.cat((d[:,100::100,:2]*1000,i[:,100::100,:2]*1000,b[:,:,None],wheel,nom,prog[:,:,None]),2)
    assert t.isfinite(out).all()
    return out.cpu().numpy()
def geometry(d,r,goal,cold):
    # Three mechanical fixtures only. No logged outcomes.
    a,b=np.array(d,dtype=float),np.array(r,dtype=float)
    u,v=goal-a,goal-b
    if cold:
        den=abs(complex(*u))+abs(complex(*v))
        z=.08*float(np.dot(u+v,b-a))/den if den else 0.
    else:z=float(.08*(np.linalg.norm(u)-np.linalg.norm(v)))
    return z
def fixture():
    cases=[]
    for mode in range(3):
        q=np.zeros((201,13));q[:,3]=1
        q[:,0]=np.arange(201)*.0003
        q[:,11:13]=q[:,:1]/.12
        if mode==1:q[:,0],q[:,1]=q[:,1].copy(),q[:,0].copy();q[:,3]=q[:,6]=math.sqrt(.5)
        j=(q,q,[[0.,0.],[0.,0.]],np.full(200,.001))
        a=cold_track(j);b=gpu_track([j],'cpu')[0]
        assert abs(a-b).max()<=1e-9 and abs(a[-1,4:9]-60).max()<=1e-9
        g=np.array([200.,0.]);r,d=[([10.,0.],[0.,0.]),([0.,5.],[0.,-5.]),([200.,0.],[200.,0.])][mode]
        z=geometry(d,r,g,True)
        assert abs(z-geometry(d,r,g,False))<=1e-9 and abs(z-[.8,0.,0.][mode])<1e-9
        cases.append([a[-1].tolist(),z])
    return cases
def pre(src,out,tag):
    cold=tag=='FORECAST';meta=[];files={}
    for base in [P,DR,IR,E0,F,H]:
        path=base/(tag+'.json');v=load(path);assert not v['labels_read']
        files[rel(path)]=sha(path);files.update(v['arrays']);meta.append(v)
    verify(files);p,d,i,e,f,h=meta
    dt,it=[np.load(base/(tag+'_TRACE.npy'),mmap_mode='r',allow_pickle=False) for base in [DR,IR]]
    flow=np.load(F/(tag+'_FLOW.npy'),mmap_mode='r',allow_pickle=False)
    assert flow.shape==(738400,6)
    jobs={};pos=0
    for n,(k,path) in sorted(src['tasks'].items()):
        u,a,b=[m['records'][n] for m in (p,d,i)]
        l,r,s=[m['arms'][n] for m in (e,f,h)]
        assert a['valid']==b['valid']==u['valid']==l['valid']==r['valid']==s['valid']
        if not a['valid']:continue
        L=100*(18-k)
        assert pos==a['start']==b['start']==r['start']==l['start']==s['start']
        assert a['ids']==b['ids']==u['ids']==l['ids'] and L==a['length']==b['length']==len(u['actions'])*100
        jobs[n]=(pos,L,a['last'],b['last'],u['actions']);pos+=L
    assert pos==738400 and len(jobs)==610
    def raw(n):
        s,l,ad,bi,cmd=jobs[n]
        return np.vstack((dt[s:s+l,:13],ad)),np.vstack((it[s:s+l,:13],bi)),cmd,flow[s:s+l,2]
    tracks={}
    if cold:
        cpus=queue.SimpleQueue()
        for core in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cpus.put(core)
        def bind():os.sched_setaffinity(0,{cpus.get()})
        def calc(n):return cold_track(raw(n))
        with ThreadPoolExecutor(14,initializer=bind) as pool:
            for j in range(0,len(jobs),112):
                resource(out);ns=list(jobs)[j:j+112]
                tracks.update(zip(ns,pool.map(calc,ns),strict=True))
    else:
        for l in [1200,1300]:
            ns=[n for n,z in jobs.items() if z[1]==l]
            for j in range(0,len(ns),48):
                resource(out);keys=ns[j:j+48]
                tracks.update(zip(keys,gpu_track([raw(n) for n in keys],'cuda'),strict=True))
    arms={}
    for n,t in tracks.items():
        q=h['arms'][n];ten=q['ten'].copy();ten[0]=float(t[-1,9])
        assert abs(ten[0]-e['arms'][n]['ten'][0])<=1e-9
        assert np.isfinite(t).all() and t.shape==(18-q['k'],10)
        arms[n]=dict(ten=ten,G=math.fsum(ten),k=q['k'],goal=[1000*x for x in q['goal']],
             history=d['records'][n]['ids'][0],track=t.tolist())
    groups={}
    for key,field in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        table=groups[key]={}
        for k,old in h['groups'][field].items():
            ns=old['names'];v=table[k]=dict(names=ns,valid=old['valid'])
            if not v['valid']:continue
            if cold:
                c=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                ten=[math.fsum(z*t for z,t in zip(c,values)) for values in zip(*(arms[n]['ten'] for n in ns))]
            else:
                a=np.array([arms[n]['ten'] for n in ns])
                ten=((a[1]-a[0]) if len(ns)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
            v.update(ten=ten,K=math.fsum(ten),same=len({(arms[n]['history'],arms[n]['k'],*arms[n]['goal']) for n in ns})==1)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,forecast_steps=pos,labels_read=False,
        columns=['D_x','D_y','I_x','I_y','I_body','I_left','I_right','P_nominal_left','P_nominal_right','K_progress'])

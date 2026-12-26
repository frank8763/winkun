"""T1281. Continuous history-driven position correction. Whitelisted predictions only."""
from t1178_control import *
from t1240_response import extract,resource
from t1243_geometry import forward
from t1251_rays import cold_rays,tensor_rays
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
D0=R/'t1260_chord_residual'
B=R/'t1245_history_slip'
P=R/'t1252_scan_clock'
U=R/'t1277_front_constraint'
C0=R/'t1278_same_pose_near'
R0=R/'t1279_carry_contrast'
COL='U_mm T_mm add_mm x_m y_m yaw_rad survival P_raw near_raw P near U_P C_near R_near dx_mm dy_mm'
RAD='D L V W rho g gamma radial_change axial_change'
def endpoint(rows):
    # Distances and velocities in SI, output SI. Cold route uses endpoint dots.
    out=[]
    for (r,c,s,u,v),(d,x,y,a,b) in zip(rows,rows[1:]):
        lon=.05*(u+a)*(c+x);lat=.05*(v+b)*(s+y)
        rot=.05*((a-u)*(x-c)+(b-v)*(y-s))
        base=.1*(u*c+s*v+a*x+b*y)
        assert abs(lon+lat+rot-base)<1e-12
        out.append([r-d,lon,lat,rot,r-d-base,.1*(x+c)*(a-u)])
    return np.asarray(out)
def transfer(h,f,gamma):
    a=math.fsum(g*g for g in h[:,5]);z=math.fsum(r*g for r,g in h[:,4:6])
    rv=[]
    for row,coef in zip(f,gamma,strict=True):
        r,g=row[4:];den=a+g*g
        val=(g*z-a*r)/den if den else 0.
        rv.append([*row,coef,val,coef*val])
    return np.array(rv)
def moments(q):
    import torch as t
    r,c,s,u,v=q.unbind(-1)
    def mid(x):return (x[:,:-1]+x[:,1:])*.5
    lon=.2*mid(u)*mid(c);lat=.2*mid(v)*mid(s)
    rot=.05*(u.diff(dim=1)*c.diff(dim=1)+v.diff(dim=1)*s.diff(dim=1))
    dist=-r.diff(dim=1)
    return t.stack((dist,lon,lat,rot,dist-lon-lat-rot,.2*mid(c)*u.diff(dim=1)),-1)
def project(h,f,gamma):
    import torch as t
    g=h[:,:,5];x=f[:,:,5]
    den=g.square().sum(1,keepdim=True)+x.square()
    weights=x.unsqueeze(-1)*g[:,None,:]/t.where(den>0,den,t.ones_like(den))[:,:,None]
    residual=(weights@h[:,:,4:5]).squeeze(-1)-f[:,:,4]*(g.square().sum(1,keepdim=True)/t.where(den>0,den,t.ones_like(den)))
    return t.cat([f,t.stack((gamma,residual,gamma*residual),-1)],-1)
def fixture():
    import torch as t
    x=np.array([[1.,1.,0.,.5,0.],[.9,1.,0.,.5,0.],[.82,.8,.6,.2,.3]])
    h=endpoint(x);v=moments(t.from_numpy(x[None]))[0].numpy()
    assert abs(h-v).max()<1e-12 and abs(h[0,4])<1e-12 and abs(h[1,3]-.012)<1e-12
    h=np.tile(h[1],(5,1));obs=np.stack([h[0],h[0],h[0],h[0]])
    obs[1:,4]+=.01;c=np.array([1.,0.,.8,.8])
    y=transfer(h,obs,c)
    other=project(*[t.from_numpy(a[None]) for a in (h,obs,c)])[0].numpy()
    assert abs(y-other).max()<1e-12 and abs(y[0,8])<1e-12 and y[1,8]==0
    mirror=x.copy();mirror[:,[2,4]]*=-1
    assert abs(endpoint(x)-endpoint(mirror)).max()<1e-12 and y[2,8]==y[3,8]<0.
    return [v[0].tolist(),v[1].tolist(),y[0].tolist(),y[1:,6:].tolist()]
def cpu(job):
    past,path,people,goal=job
    x,y,theta=path.T
    z=np.r_[0j,x+1j*y];h=np.exp(1j*np.r_[0.,theta]);dz=np.diff(z)
    axial=(dz*h[:-1].conj()).real*1000
    line=complex(*goal)-z[::100]
    unit=np.divide(line,abs(line),out=np.zeros_like(line),where=abs(line)>0.)
    view=unit*h[::100].conj()
    speed=np.r_[complex(*past[-1,3:]),dz[99::100]*500*h[100::100].conj()]
    f=endpoint(np.column_stack((abs(line),view.real,view.imag,speed.real,speed.imag)))
    hist=endpoint(past)
    j=np.arange(1.,101.);w=j*(100-j);w/=math.fsum(w)
    gamma=((h[:-1].reshape(-1,100)@w)*unit[1:].conj()).real
    pred=transfer(hist,f,gamma)
    inc=(pred[:,8,None]*1000*w).ravel()
    change=np.cumsum(inc*h[:-1]);new=z.copy();new[1:]+=.001*change
    actual=np.diff(new)*h[:-1].conj()*1000
    assert np.max(abs(actual.real-axial-inc))<1e-9
    q=np.zeros((len(theta),13));q[:,0]=new[1:].real;q[:,1]=new[1:].imag
    q[:,3]=np.cos(.5*theta);q[:,6]=np.sin(.5*theta)
    p=-80*np.diff(abs(complex(*goal)-new)).clip(-.02,.02)
    n=cold_rays(q,forward(people,len(theta),True))[:,1]
    return np.stack([axial,actual.real,inc,q[:,0],q[:,1],theta,p,n,change.real,change.imag],1),pred,hist
def gpu(jobs):
    import torch as t
    def cast(a):return t.as_tensor(np.stack(a),device='cuda',dtype=t.float64)
    past,path,people,goal=map(cast,zip(*jobs))
    b,L,_=path.shape
    base=t.cat((path.new_zeros((b,1,3)),path),1);theta=base[:,:,2]
    fwd=t.stack([theta.cos(),theta.sin()],-1)
    dz=base[:,:,:2].diff(dim=1)
    axial=1000.*(dz*fwd[:,:-1]).sum(-1)
    line=goal[:,None,:]-base[:,::100,:2]
    rad=line.norm(dim=-1,keepdim=True)
    face=line/t.where(rad>0,rad,t.ones_like(rad))
    front=fwd[:,::100];left=t.stack((-front[:,:,1],front[:,:,0]),-1)
    axis=t.stack([front,left],-1)
    view=(face.unsqueeze(-1)*axis).sum(2)
    vel=(dz[:,99::100,:,None]*axis[:,1:]).sum(2)*500
    speed=t.cat([past[:,-1:,3:],vel],1)
    f=moments(t.cat((rad,view,speed),-1));hist=moments(past)
    j=t.arange(1,101,dtype=t.float64,device='cuda')
    w=j*(100-j);w=w/w.sum()
    gamma=((fwd[:,:-1].reshape(b,-1,100,2)*face[:,1:,None,:]).sum(-1)*w).sum(-1)
    pred=project(hist,f,gamma)
    inc=(pred[:,:,8:9]*w*1000.).reshape(b,L)
    newstep=dz+.001*inc.unsqueeze(-1)*fwd[:,:-1]
    xy=newstep.cumsum(1)
    disp=(xy-path[:,:,:2])*1000.
    corrected=1000.*(newstep*fwd[:,:-1]).sum(-1)
    assert (corrected-axial-inc).abs().max().item()<1e-9
    dist=(goal[:,None,:]-t.cat((base[:,:1,:2],xy),1)).norm(dim=-1)
    pay=(dist[:,:-1]-dist[:,1:]).clamp(-.02,.02)*80
    q=path.new_zeros((b,L,13));q[:,:,:2]=xy;q[:,:,3]=(.5*path[:,:,2]).cos();q[:,:,6]=(.5*path[:,:,2]).sin()
    centers=people[:,None,:,:2]+people[:,None,:,2:]*t.arange(1,L+1,device='cuda',dtype=t.float64)[None,:,None,None]*.002
    # Bound the intermediate beam tensor by sharing one allocation per sub-batch.
    nr=tensor_rays(q.reshape(-1,13),centers.reshape(-1,2,2))[:,1].reshape(b,L)
    val=t.stack((axial,corrected,inc,xy[:,:,0],xy[:,:,1],path[:,:,2],pay,t.as_tensor(nr,device='cuda'),disp[:,:,0],disp[:,:,1]),-1)
    return list(zip(val.cpu().numpy(),pred.cpu().numpy(),hist.cpu().numpy(),strict=True))
def pre(src,out,tag):
    cold=tag=='FORECAST';files={};meta=[]
    for base in (D0,B,P,U,C0,R0):
        f=base/(tag+'.json');obj=load(f);assert not obj['labels_read']
        files[rel(f)]=sha(f);files.update(obj.get('arrays',{}));meta.append(obj.get('data',obj))
    verify(files);d,b,p,u,c,r=meta
    def arr(base,suffix='_DELTA'):
        f=base/(tag+suffix+'.npy');assert rel(f) in files
        return np.load(f,mmap_mode='r',allow_pickle=False)
    dt,ut,ct,rt=arr(D0,'_TRACE'),arr(U),arr(C0),arr(R0)
    arms={};names=sorted(r['arms']);buf=np.empty((738400,16));pos=0
    for n in names:
        k,folder=src['tasks'][n];o=d['records'][n]
        assert o['ids']==p['records'][n]['ids']==b['predictions'][n]['ids']
        assert o['start']==pos and all(m['arms'][n]['start']==pos for m in (u,c,r))
        assert o['length']==100*(18-k)
        arms[n]=dict(start=pos,length=o['length'],ids=o['ids'],k=k)
        pos+=o['length'];f=ROOT/folder/'decisions.jsonl';files[rel(f)]=sha(f)
    assert len(arms)==610 and pos==738400
    def span(n):
        w=arms[n];return slice(w['start'],w['start']+w['length'])
    def read(n):
        k,folder=src['tasks'][n];sl=span(n)
        with (ROOT/folder/'decisions.jsonl').open('rb') as fd:seq,act,ids=extract(fd,k,cold)
        actions=p['records'][n]['actions']
        assert arms[n]['ids']==ids and len(actions)==18-k and actions[0]==act.astype('f4').tolist()
        assert np.max(abs(seq[:,112]-1+np.arange(k-5,k+1)/18))<3e-7
        past=seq[:,[48,50,49,53,54]]*[10.,1.,1.,1.,1.]
        assert np.all(past[:,0]<20) and np.max(abs(past[:,3:]))<2
        return past,rt[sl,:3],np.asarray(b['predictions'][n]['people']),10*seq[-1,51:53]
    cores=queue.SimpleQueue()
    for j in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(j)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for length in (1200,1300):
            keys=[n for n in names if arms[n]['length']==length]
            step=28 if cold else 12
            for j in range(0,len(keys),step):
                resource(out);ns=keys[j:j+step]
                jobs=list(pool.map(read,ns))
                vals=pool.map(cpu,jobs) if cold else gpu(jobs)
                for n,job,(v,pred,hist) in zip(ns,jobs,vals,strict=True):
                    sl=span(n);s=ct[sl,0]
                    assert np.max(abs(v[:,2].reshape(-1,100).sum(1)-1000*pred[:,8]))<1e-9
                    z=buf[sl];z[:,:6]=v[:,:6];z[:,6]=s;z[:,7:9]=v[:,6:8]
                    z[:,9:11]=s[:,None]*v[:,6:8];z[:,11]=s*ct[sl,1];z[:,12]=ct[sl,4];z[:,13]=rt[sl,8];z[:,14:]=v[:,8:]
                    assert np.max(abs(z[:,11]-ut[sl,7]))<1e-9
                    t=r['arms'][n]['ten'].copy()
                    assert max(abs(sum(z[:,11])-t[0]),abs(sum(z[:,13])-t[6]))<1e-9
                    t[0],t[6]=[math.fsum(z[:,i]) if cold else float(z[:,i].sum()) for i in (9,10)]
                    arms[n].update(ten=t,G=math.fsum(t),history=hist.tolist(),radial=pred.tolist(),goal=job[3].tolist(),velocity=job[0][-1,3:].tolist())
    groups={}
    for field,prior in r['groups'].items():
        g=groups[field]={}
        for k,v in prior.items():
            ns=v['names'];w=g[k]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            rows=[arms[n]['ten'] for n in ns]
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                ten=[math.fsum(u*z for u,z in zip(col,co)) for col in zip(*rows)]
            else:
                q=np.array(rows);ten=(q[1]-q[0] if len(q)==2 else (q[3]-q[2])-(q[1]-q[0])).tolist()
            assert max(abs(ten[i]-v['ten'][i]) for i in range(10) if i not in (0,6))<1e-9
            w.update(ten=ten,T=math.fsum(ten),R=v['R'])
    return dict(inputs=files,arrays=save(out,tag+'_DELTA',buf),data=dict(arms=arms,groups=groups),
        columns=COL,radial_SI=RAD,forecast_steps=pos,labels_read=False,internal_steps=0)

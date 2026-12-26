"""T1280. Continuous history-driven position correction. Whitelisted predictions only."""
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
Y=R/'t1273_clipped_impulse'
U=R/'t1277_front_constraint'
C0=R/'t1278_same_pose_near'
R0=R/'t1279_carry_contrast'
COL='U_mm S_mm add_mm x_m y_m yaw_rad survival P_raw near_raw P near U_P C_near R_near dx_mm dy_mm'
def scalar(row,cmd):
    u,v,w,l,r=row
    t=math.tan(math.radians(25.)*cmd[1])
    f=[.15*(1.+cmd[0])**2-u]
    for side,phi in ((-1,l),(1,r)):
        a=.5*(phi+math.atan(t/(1.+.45*side*t)))
        normal=(v+.30*w)*math.cos(a)-(u+side*.27*w)*math.sin(a)
        f.append(-math.sin(a)*normal)
    return f
def history(rows,cmd,e):
    f=[scalar(a,b) for a,b in zip(rows,cmd,strict=True)]
    def dot(a,b):return math.fsum(x*y for x,y in zip(a,b,strict=True))
    h=f[:5];energy=math.fsum(dot(x,x) for x in h);vals=[]
    for x in f[5:]:
        den=energy+dot(x,x)
        w=[dot(v,x)/den if den else 0. for v in h]
        assert dot(w,w)<=.25+1e-12
        vals.append(dot(w,e))
    return np.array(vals)
def vector(rows,cmd,e):
    import torch as t
    u,v,w,l,r=rows.unbind(-1)
    side=u.new_tensor([-1.,1.])
    turn=t.tan(cmd[...,1]*(math.pi*25/180)).unsqueeze(-1)
    angle=(rows[...,3:]+t.atan(turn/(1.+side*.45*turn)))/2.
    sin=angle.sin()
    feat=((u[...,None]+side*.27*w[...,None])*sin-(v+.30*w)[...,None]*angle.cos())*sin
    f=t.cat([(.15*(1+cmd[...,0]).square()-u)[...,None],feat],-1)
    h,x=f[:,:5],f[:,5:]
    den=h.square().sum((1,2))[:,None]+x.square().sum(-1)
    weights=(x@h.transpose(1,2))/t.where(den>0.,den,t.ones_like(den))[:,:,None]
    assert bool((weights.square().sum(-1)<=.25+1e-12).all())
    return (weights@e.unsqueeze(-1)).squeeze(-1)
def fixture():
    import torch as t
    z=np.zeros((6,5));a=np.zeros((6,2));a[:,0]=-1;e=np.arange(1.,6.)
    def both(z,a):
        y=history(z,a,e)
        g=vector(*[t.from_numpy(d[None,...]) for d in (z,a,e)]).numpy()[0]
        assert np.max(abs(y-g))<1e-12
        return float(y[0])
    empty=both(z,a);assert empty==0.
    a[:,0]=0.;equal=both(z,a);assert abs(equal-2.5)<1e-12
    z[:]=[.13,.03,.15,.1,.2];a[:,1]=.4
    plus=both(z,a);z[:,1:3]*=-1;z[:,3:]=-z[:,[4,3]];a[:,1]*=-1
    minus=both(z,a);assert abs(plus-minus)<1e-12
    d=np.cumsum(np.tile(np.arange(1,101)*.00002,2))
    assert np.max(abs(d[[99,100,199]]-[.101,.10102,.202]))<1e-12
    return [empty,equal,[plus,minus],d[[99,100,199]].tolist()]
def cpu(job):
    past,cmd,e,path,steer,people,goal=job
    x,y,theta=path.T
    z=np.r_[0j,x+1j*y];h=np.exp(1j*np.r_[0.,theta]);dz=np.diff(z)
    axial=(dz*h[:-1].conj()).real*1000
    vel=dz[99:-1:100]*h[100:-1:100].conj()*500
    rate=np.angle(h[100:-1:100]*h[99:-2:100].conj())*500
    rows=np.vstack([past,np.column_stack([vel.real,vel.imag,rate,steer])])
    pred=history(rows,cmd,e)
    inc=(pred[:,None]*np.arange(1,101)*.02).ravel()
    change=np.cumsum(inc*h[:-1]);new=z.copy();new[1:]+=.001*change
    actual=np.diff(new)*h[:-1].conj()*1000
    assert np.max(abs(actual.real-axial-inc))<1e-9
    q=np.zeros((len(theta),13));q[:,0]=new[1:].real;q[:,1]=new[1:].imag
    q[:,3]=np.cos(.5*theta);q[:,6]=np.sin(.5*theta)
    p=-80*np.diff(abs(complex(*goal)-new)).clip(-.02,.02)
    n=cold_rays(q,forward(people,len(theta),True))[:,1]
    return np.stack([axial,actual.real,inc,q[:,0],q[:,1],theta,p,n,change.real,change.imag],1),pred
def gpu(jobs):
    import torch as t
    def cast(a):return t.as_tensor(np.stack(a),device='cuda',dtype=t.float64)
    past,cmd,e,path,steer,people,goal=map(cast,zip(*jobs))
    b,L,_=path.shape
    base=t.cat((path.new_zeros((b,1,3)),path),1);theta=base[:,:,2]
    fwd=t.stack([theta.cos(),theta.sin()],-1)
    dz=base[:,:,:2].diff(dim=1)
    axial=1000.*(dz*fwd[:,:-1]).sum(-1)
    vel=dz[:,99:-1:100]*500;end=fwd[:,100:-1:100]
    u=(vel*end).sum(-1);v=vel[:,:,1]*end[:,:,0]-vel[:,:,0]*end[:,:,1]
    d=theta.diff(dim=1)[:,99:-1:100]
    speed=t.stack([u,v,500*t.atan2(d.sin(),d.cos())],-1)
    rows=t.cat([past,t.cat([speed,steer],-1)],1)
    pred=vector(rows,cmd,e)
    inc=(pred[...,None]*(t.arange(1,101,dtype=t.float64,device='cuda')/50.)).reshape(b,L)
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
    return list(zip(val.cpu().numpy(),pred.cpu().numpy(),strict=True))
def pre(src,out,tag):
    cold=tag=='FORECAST';files={};meta=[]
    for base in (D0,B,P,Y,U,C0,R0):
        f=base/(tag+'.json');obj=load(f);assert not obj['labels_read']
        files[rel(f)]=sha(f);files.update(obj.get('arrays',{}));meta.append(obj.get('data',obj))
    verify(files);d,b,p,y,u,c,r=meta
    def arr(base,suffix='_DELTA'):
        f=base/(tag+suffix+'.npy');assert rel(f) in files
        return np.load(f,mmap_mode='r',allow_pickle=False)
    dt,ut,ct,rt=arr(D0,'_TRACE'),arr(U),arr(C0),arr(R0)
    arms={};names=sorted(r['arms']);buf=np.empty((738400,16));pos=0
    for n in names:
        k,folder=src['tasks'][n];o=d['records'][n]
        assert o['ids']==p['records'][n]['ids']==b['predictions'][n]['ids']
        assert o['start']==pos and all(m['arms'][n]['start']==pos for m in (u,y,c,r))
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
        past=seq[:,[53,54,55,113,114]]*[1.,1.,2.,.5,.5]
        cmd=np.vstack((seq[1:,117:119],np.array(actions)))
        e=np.asarray([h['innovation'] for h in y['arms'][n]['history']])
        assert e.shape==(5,)
        steer=dt[sl][100::100][:,[7,9]]+ut[sl][99:-1:100,5:7]*.001
        return past,cmd,e,rt[sl,:3],steer,np.asarray(b['predictions'][n]['people']),10*seq[-1,51:53]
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
                for n,job,(v,pred) in zip(ns,jobs,vals,strict=True):
                    sl=span(n);s=ct[sl,0]
                    assert np.max(abs(v[:,2].reshape(-1,100).sum(1)-101*pred))<1e-9
                    z=buf[sl];z[:,:6]=v[:,:6];z[:,6]=s;z[:,7:9]=v[:,6:8]
                    z[:,9:11]=s[:,None]*v[:,6:8];z[:,11]=s*ct[sl,1];z[:,12]=ct[sl,4];z[:,13]=rt[sl,8];z[:,14:]=v[:,8:]
                    assert np.max(abs(z[:,11]-ut[sl,7]))<1e-9
                    t=r['arms'][n]['ten'].copy()
                    assert max(abs(sum(z[:,11])-t[0]),abs(sum(z[:,13])-t[6]))<1e-9
                    t[0],t[6]=[math.fsum(z[:,i]) if cold else float(z[:,i].sum()) for i in (9,10)]
                    arms[n].update(ten=t,G=math.fsum(t),history=job[2].tolist(),innovation=pred.tolist())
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
            w.update(ten=ten,S=math.fsum(ten),R=v['R'])
    return dict(inputs=files,arrays=save(out,tag+'_DELTA',buf),data=dict(arms=arms,groups=groups),
        columns=COL,forecast_steps=pos,labels_read=False,internal_steps=0)

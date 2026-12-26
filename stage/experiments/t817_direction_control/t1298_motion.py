"""Sealed motion increments only. Never opens scoring data."""
from t1178_control import *
from t1290_motion import poolmap,resource,save
from t1243_geometry import yaw
from t1288_rays import engine,I,Q,V,AZ
import numpy as np,math,cmath
U=R/'t1294_response_limit'
def turn(p,q,v,rz,cold):
    n=len(p)
    if cold:
        t=np.exp(1j*q);s=np.exp(1j*v)
        pre=np.r_[1+0j,s[:-1]]
        x=np.r_[1+0j,t[99:-1:100]].repeat(100)
        y=np.r_[1+0j,s[99:-1:100]].repeat(100)
        u=np.diff(p[:,0]+1j*p[:,1],prepend=0j)-x*((x+y).conjugate()*pre).real*.5*(rz[:,0]-rz[:,1])
        b=s/t
        mid=b+np.r_[1+0j,b[:-1]]
        assert np.min(abs(mid))>1e-12
        d=u*(mid/abs(mid));z=np.cumsum(d)[99::100];w=np.cumsum(u)[99::100]
        return np.c_[z.real,z.imag],np.c_[w.real,w.imag],float(np.max(abs(abs(d)-abs(u))))
    h=np.r_[0.,q[99:-1:100]].repeat(100);k=np.r_[0.,v[99:-1:100]].repeat(100)
    e=np.r_[0.,v[:-1]];r=(rz[:,0]-rz[:,1])*(np.cos(e-h)+np.cos(e-k))/2
    base=np.diff(p,axis=0,prepend=np.zeros((1,2)))-r[:,None]*np.c_[np.cos(h),np.sin(h)]
    a=v-q;last=np.r_[0.,a[:-1]]
    step=np.arctan2(np.sin(a-last),np.cos(a-last))
    assert np.min(np.abs(np.cos(step*.5)))>5.e-13
    th=last+step*.5
    xy=base*np.cos(th[:,None])+base[:,::-1]*[-1.,1.]*np.sin(th[:,None])
    def group(x):return x.reshape(n//100,100,2).sum(1).cumsum(0)
    return group(xy),group(base),float(np.max(abs(np.linalg.norm(base,axis=1)-np.linalg.norm(xy,axis=1))))
def fixture():
    rows=[]
    for a,b,ang in [(0.,0.,0.),(0.,math.pi/2,math.pi/4),(math.pi/2,0.,-math.pi/4),(.2,.2,0.),(0.,-math.pi/2,-math.pi/4),(3.,-3.,math.pi-3.)]:
        xy=np.ones((100,2));xy[:,1]=0.
        for cold in (True,False):
            p,w,e=turn(xy,np.full(100,a),np.full(100,b),np.zeros((100,2)),cold)
            assert e<1e-12 and abs(complex(*p[0])-cmath.exp(1j*ang))<1e-12 and abs(w[0,0]-1)<1e-12
        rows.append([a,b,ang])
    return rows
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def data(d,key):
        p=d/(tag+'.json');v=load(p);assert not v['labels_read']
        files[rel(p)]=sha(p);files.update(v['arrays'])
        f=d/(tag+'_'+key+'.npy');assert rel(f) in v['arrays']
        return v,np.load(f,mmap_mode='r',allow_pickle=False)
    i,tr=data(I,'TRACE');q0,q=data(Q,'DRIVE');v0,v=data(V,'DRIVE');u0,u=data(U,'LIMIT');verify(files)
    arms=u0['data']['arms'];assert len(arms)==610
    def one(n):
        o,l=arms[n];a=q0['data']['arms'][n];b=v0['data']['arms'][n];h=i['records'][n]
        s=a['start'];assert b['start']==h['start']==s and a['ids']==b['ids']==h['ids']
        assert l==17-src['tasks'][n][0]
        j=slice(s,s+l*100);x=tr[s+1:s+l*100+1,:7]
        if cold:
            w,f,g,t=x[:,3:7].T
            hq=np.angle(1.-2*(g*g+t*t)+2j*(w*t+f*g))+q[j,16]
        else:hq=yaw(x)+q[j,16]
        z,base,err=turn(x[:,:2]+q[j,14:16],hq,v[j,2],v[j,22:24],cold)
        gap=float(abs(base-u[o:o+l,:2]).max())
        assert max(gap,err)<1.e-9 and np.max(abs(u[o:o+l,2]-v[j,2][99::100]))<1e-9
        return z,gap,err
    units=poolmap(sorted(arms,key=lambda n:arms[n][0]),one,out)
    pose=np.column_stack([np.vstack([z for z,g,e in units]),u[:,2:7]])
    resource(out);arr=np.column_stack([pose,engine(pose,cold)])
    assert arr.shape==(6774,199) and np.isfinite(arr).all()
    return dict(data=dict(arms=arms,closure=max(g for z,g,e in units),norm_error=max(e for z,g,e in units),
        columns='R98 x,y,yaw,p0 xy,p1 xy, 96 ranges and 96 codes'),frames=len(arr),inputs=files,
        arrays=save(out,tag+'_TURN',arr),labels_read=False)

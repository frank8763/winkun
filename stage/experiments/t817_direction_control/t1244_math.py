"""Independent complex-plane and tensor measurements of motion in a fork-fixed frame.
Columns in mm and mrad: x, y, yaw, W_L, W_R, body-track, U_L, U_R, steer_L, steer_R.
"""
import math, numpy as np
def cpu(x,u):
    h=len(x)-1
    assert len(u)==h
    w,i,j,k=x[:,3:7].T
    axis=(1-2*(j*j+k*k))+2j*(w*k+i*j)
    axis/=np.abs(axis)
    loc=x[:,0]+1j*x[:,1]
    shift=1000*(loc-loc[0])*axis[0].conjugate()
    body=1000*(np.diff(loc)*axis[:-1].conjugate()).real
    yaw=1000*np.unwrap(np.angle(axis*axis[0].conjugate()))
    speed=1.25*(1+u[:,0])**2
    t=.9*np.tan(u[:,1]*math.radians(25))
    target=np.column_stack((speed*(1-t),speed*(1+t))).clip(-20.,20.)
    q=120*(x[:,11:13]-x[0,11:13])
    nominal=np.vstack((np.zeros(2),np.cumsum(.24*target,0)))
    return np.column_stack((shift.real,shift.imag,yaw,q,np.r_[0.,body.cumsum()],nominal,1000*x[:,[7,9]])),target
def tensor(batch,device):
    import torch as t
    lens=[len(x)-1 for x,u in batch]
    n=max(lens)
    x=np.stack([np.pad(x,((0,n-h),(0,0)),mode='edge') for (x,u),h in zip(batch,lens)])
    u=np.stack([np.pad(u,((0,n-h),(0,0))) for (x,u),h in zip(batch,lens)])
    def cast(a):return t.as_tensor(a,dtype=t.float64,device=device)
    a,b=cast(x),cast(u)
    w,i,j,k=a[:,:,3:7].unbind(2)
    theta=t.atan2(2*(w*k+i*j),1-2*(j*j+k*k))
    d=t.diff(theta,dim=1)
    turn=t.atan2(d.sin(),d.cos())
    shifted=a[:,:,:2]-a[:,:1,:2];p,q=shifted.unbind(2)
    c,s=theta[:,:1].cos(),theta[:,:1].sin()
    z=1000*(p*c+q*s);y=1000*(q*c-p*s)
    dx,dy=t.diff(a[:,:,:2],dim=1).unbind(2)
    body=1000*(dx*theta[:,:-1].cos()+dy*theta[:,:-1].sin())
    speed=5.*((1.+b[:,:,0])/2.)**2
    steer=b[:,:,1]*(25.*math.pi/180)
    ratio=t.tan(steer)*(.27/.60)
    target=t.stack((speed-2*speed*ratio,speed+2*speed*ratio),2).clamp(-20.,20.)
    def accum(tick):
        return t.cat([t.zeros((len(batch),1),device=device,dtype=t.float64),tick.cumsum(1)],1)
    left,right=(120*t.diff(a[:,:,11:13],dim=1)).unbind(2)
    out=t.stack((z,y,accum(1000*turn),accum(left),accum(right),accum(body),
                 accum(target[:,:,0]*.24),accum(target[:,:,1]*.24),a[:,:,7]*1000,a[:,:,9]*1000),2)
    out=out.cpu().numpy();target=target.cpu().numpy()
    return [(x[:h+1].copy(),v[:h].copy()) for x,v,h in zip(out,target,lens)]
def components(delta,cold):
    x,y,psi,l,r,b,u,v,p,q=delta
    if cold:
        w=.5*(l+r);a=.5*(u+v)
        yw=(r-l)/.54;yu=(v-u)/.54
        dx=[a,w-a,b-w,x-b];dy=[yu,yw-yu,psi-yw]
    else:
        dx=[(u+v)/2,((l-u)+(r-v))/2,((b-l)+(b-r))/2,x-b]
        dy=[(v-u)/.54,((r-v)-(l-u))/.54,psi+(l-r)/.54]
    assert abs(sum(dx)-x)<=1.e-9 and abs(sum(dy)-psi)<=1.e-9
    return dict(x=float(x),y=float(y),yaw=float(psi),wheels=[float(l),float(r)],targets=[float(u),float(v)],
                along=list(map(float,dx)),turn=list(map(float,dy)))
def sg(z):return int(z>1.e-10)-int(z< -1.e-10)
def signs(head,rest):
    t=head+rest
    return dict(first=head,tail=rest,total=t,first_same=sg(head)==sg(t)!=0,cancel=sg(head)*sg(rest)==-1,
         continuation_dominates=sg(rest)==sg(t)!=0 and abs(rest)-abs(head)>1.e-9)
def segments(L):
    return [(i,min(i+100,L)) for i in range(0,L,100)]
def fixture():
    cases=[]
    for n in [0,100,101,201]:
        q=np.zeros((n+1,13));a=(math.pi-.01)+.001*np.arange(n+1)
        q[:,3]=np.cos(a/2);q[:,6]=np.sin(a/2)
        q[:,0]=np.arange(n+1)*.00001
        q[:,11]=np.arange(n+1)*.002;q[:,12]=np.arange(n+1)*.003
        u=np.tile([[1.,1.],[-1.,-1.],[0.,.25]],(100,1))[:n]
        cases.append((q,u))
    independent=[cpu(x,u) for x,u in cases]
    main=tensor(cases,'cpu')
    errs=[]
    for (a,b),(c,d) in zip(independent,main):
        n=len(b)
        assert [len(segments(n)),sum(j-i for i,j in segments(n))]==[(n+99)//100,n]
        assert abs(a[-1,2]-n)<1.e-9
        e=max(float(np.abs(a-c).max()),float(np.abs(b-d).max(initial=0.)))
        assert e<=1.e-9
        for i,j in segments(n):
            components(a[j]-a[i],True);components(c[j]-c[i],False)
        errs.append(e)
    return errs

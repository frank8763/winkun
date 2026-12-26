"""CPU reference. Pairwise signs, wrapped yaw, direct stratification."""
from t1208_control import *

def sign(x):
    return (x>EPS).astype(np.int8)-(x< -EPS).astype(np.int8)
def opposite(a,b):
    return sign(a)*sign(b)==-1
def split(tag):
    terms=fixed(tag,'contributions')
    w,a,b,u,v=terms.transpose(2,0,1)
    left=a+u;right=b+v;steer=left+right;s=w+steer
    response=np.stack((w,left,right,steer,s),axis=2)
    pairs=[(a,u),(b,v),(left,right),(w,steer)]
    mass=np.abs(terms).sum(2)
    cancel=np.stack([mass]+[abs(x)+abs(y)-abs(x+y) for x,y in pairs],axis=2)
    assert np.max(abs(cancel[:,:,1:].sum(2)+abs(s)-mass))<EPS
    mode=np.full(w.shape,3,np.int8)
    mode[sign(w)*sign(steer)==1]=2
    mode[opposite(w,steer)&(sign(s)==sign(w))]=0
    mode[opposite(w,steer)&(sign(s)==sign(steer))]=1
    flags=np.stack([mode]+[opposite(x,y) for x,y in pairs]+
              [sign(x)!=sign(s) for x in (steer,w+right,w+left)]+
              [sign(z) for z in (w,left,right,steer,s,fixed(tag,'old'))],axis=2).astype(np.int8)
    return dict(response=response,cancel=cancel,flags=flags)

def yaw(q):
    w,x,y,z=q.T
    h=np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y))
    return np.arctan2(np.sin(h-h[0]),np.cos(h-h[0]))
def classify(r,q):
    out=np.full(q.shape,4,np.int8)
    out[abs(q)>abs(r)+EPS]=3
    out[abs(q)>2*abs(r)+EPS]=2
    out[opposite(r,q)]=1
    out[(sign(r)==0)|(sign(q)==0)]=0
    return out

def score(tag,names,fold):
    w,c,h,p,q,y,cache,geom,L=evidence(tag,names)
    r=np.zeros(p.shape)
    for i,n in enumerate(L):
        r[i,:n]=y[i,:n] if i<648 else 1000*(yaw(cache[i-648])-yaw(geom[i-648,:n]))
    valid=np.arange(300)<L[:,None]
    tr=(sign(p)==sign(r)).astype(np.int8)*2+(sign(q)==sign(r)).astype(np.int8)
    cl=classify(r,q)
    classes=np.stack((tr,cl),axis=2)
    classes[~valid]=-1
    err=np.stack([abs(r),abs(r-p),abs(r-q)],axis=2)
    per=np.zeros((1220,3,11))
    for i,n in enumerate(L):
        for k in range(3):
            a=slice(k*100,min(n,(k+1)*100))
            ar=err[i,a]
            per[i,k,0]=len(ar)
            per[i,k,1:5]=np.bincount(tr[i,a],minlength=4)
            per[i,k,5::2]=ar.sum(0);per[i,k,6::2]=(ar*ar).sum(0)
    def account(i,j):
        n=len(i)
        if not n:return dict(n=0,arms=0)
        t=tr[i,j];v=cl[i,j];b=h[i,j];a=c[i,j];z=r[i,j];e=err[i,j]
        cost=[e[:,2]-e[:,0],e[:,2]**2-e[:,0]**2,e[:,2]-e[:,1],e[:,2]**2-e[:,1]**2]
        def signed_sum(mask):
            return [int(mask.sum())]+[float(x[mask].sum()/n) for x in cost]
        def quadrants(mask):
            return [int(mask.sum()),*np.bincount(t[mask],minlength=4).tolist(),
                    *[float(x[mask].sum()/n) for x in cost[2:]]]
        parts=[]
        for k,x in enumerate([p[i,j],q[i,j]],1):
            mag=abs(abs(x)-abs(z))
            dir1=np.where(z*x<0,2*np.minimum(abs(x),abs(z)),0.)
            dir2=np.where(z*x<0,4*abs(x*z),0.)
            assert np.max(abs(mag+dir1-e[:,k]))<=1e-9
            assert np.max(abs(mag**2+dir2-e[:,k]**2))<=1e-9
            parts.append([float(val.mean()) for val in [mag,dir1,mag**2,dir2]])
        return dict(n=n,arms=len(np.unique(i)),trans=np.bincount(t,minlength=4).tolist(),
                    errors=[[float(x.mean()),float(np.sqrt(np.mean(x*x)))] for x in e.T],
                    mass=[float(x.mean()) for x in a.T],components=parts,
                    categories=[signed_sum(v==k) for k in range(5)],
                    moves=[signed_sum(t==k) for k in range(4)],
                    mode=[quadrants(b[:,0]==k) for k in range(4)],
                    opposing=[quadrants(b[:,k]==1) for k in range(1,5)],
                    decisive=[quadrants(b[:,k]==1) for k in range(5,8)])
    cells={}
    for batch,keep in [('original',np.arange(1220)<648),('grid',np.arange(1220)>=648),('all',np.ones(1220,bool))]:
        health()
        ii,jj=np.nonzero(valid&keep[:,None])
        masks={'prefix':jj>=0,'terminal':jj==299,'endpoint':jj+1==L[ii]}
        for k in range(3):
            piece=jj//100==k
            masks[f'steps_{1+100*k}_{100+100*k}']=piece
            masks['complete_'+str(k)]=piece&(L[ii]==300)
        for k in range(5):
            cuts=fold[ii]==k
            masks[f'fold_{k}']=cuts
            for m in range(3):masks[f'fold_{k}_segment_{m}']=cuts&(jj//100==m)
        if batch=='grid':
            for name,b in [('f2',fold[ii]==2),('others',fold[ii]!=2)]:
                masks[name+'_early']=b&(jj<200);masks[name+'_late']=b&(jj>=200)
        for key,mask in masks.items():cells[batch+'/'+key]=account(ii[mask],jj[mask])
    focus={}
    for name in CASES:
        i=names.index(name);n=int(L[i]);j=n-1
        focus[name]=dict(length=n,fold=int(fold[i]),end=[float(a[i,j]) for a in [r,p,q]],
            response=w[i,j].tolist(),flags=h[i,j].tolist(),prefix=account(np.full(n,i),np.arange(n)),
            segments=per[i].tolist())
    code=h[names.index(CASES[2]),299,8:]
    members={}
    for i,n in enumerate(names):
        if L[i]==300 and np.array_equal(code,h[i,299,8:]):
            members[n]=[int(sign(r[i,299])),int(sign(p[i,299])),int(sign(q[i,299]))]
    conflict=dict(code=code.tolist(),members=members,
        lost=[k for k in sorted(members) if members[k][0]==members[k][1] and members[k][0]!=-1])
    return dict(target=r,classes=classes,per_arm=per),dict(cells=cells,focus=focus,conflict=conflict,names=names)

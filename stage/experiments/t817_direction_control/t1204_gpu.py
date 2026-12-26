from t1204_register import *
import torch as t,math
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def solve(keys,items,arr,scale):
    l=None;h=None;bad=[];signs={}
    def sign(x):return int(x>0)-int(x<0)
    actual=t.stack((arr[:,0],arr[:,1]-arr[:,0]),1).sign().int().tolist()
    for k,(a,b,st),sg in zip(keys,items,actual,strict=True):
        step=b-a
        assert sg==[sign(a),sign(step)]
        signs[k]=sg+[st]
        if step==0:
            if a<int(st):bad.append(k)
            continue
        n=-a*sign(step);d=abs(step);rec=(n,d,st,k,a,b)
        old=l if step>0 else h
        cross=0 if old is None else n*old[1]-old[0]*d
        if old is None or cross*step>0 or (not cross and st and not old[2]):
            if step>0:l=rec
            else:h=rec
    def feasible(lo,hi):
        if bad:return False
        if lo is None or hi is None:return True
        x=lo[0]*hi[1]-hi[0]*lo[1]
        return x<0 or x==0 and not lo[2] and not hi[2]
    r=feasible(l,h)
    box=feasible((0,1,False) if l is None or l[0]<0 else l,(1,1,False) if h is None or h[0]>h[1] else h)
    limits={}
    for name,q in [('lower',l),('upper',h)]:
        if q:
            n,d,st,k,a,b=q;g=math.gcd(n,d)
            limits[name]=[k,st,n/d,str(n//g)+'/'+str(d//g),[a/scale,b/scale]]
    return dict(signs=signs,constant_fail=bad,limits=limits,real=r,box=box)
def run(out):
    assert load(out/'CHECK.json')['status']=='SEALED'
    assert solve(['a','b'],[(0,1,False),(0,-1,False)],gpu([[0,1],[0,-1]]),1)['box']
    assert not solve(['a','b'],[(0,1,True),(0,-1,False)],gpu([[0,1],[0,-1]]),1)['real']
    assert not solve(['c'],[(0,0,True)],gpu([[0,0]]),1)['box']
    pts=load(out/'MAIN_VIEW.json')['findings']
    pairs=sorted(load(U/'MAIN.json')['findings'])
    p,n=zip(*(k.split('|') for k in pairs));ps=set(p);ns=set(n)
    keys=sorted(ps|ns);assert len(keys)==780 and len(ps)==5 and len(ns)==775 and len(pairs)==3875
    scale=max(x.as_integer_ratio()[1] for k in keys for x in pts[k])
    def integer(x):
        u,v=x.as_integer_ratio();return u*(scale//v)
    z={k:tuple(map(integer,pts[k])) for k in keys}
    zero=[(z[k][0],z[k][1],False) if k in ps else (-z[k][0],-z[k][1],True) for k in keys]
    mat=gpu([pts[k] for k in keys])*gpu([[1] if k in ps else [-1] for k in keys])
    line=[(z[i][0]-z[j][0],z[i][1]-z[j][1],True) for i,j in zip(p,n)]
    arr=gpu([pts[i] for i in p])-gpu([pts[j] for j in n])
    return dict(origin=solve(keys,zero,mat,scale),ordered=solve(pairs,line,arr,scale))
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    if role=='MAIN_VIEW':
        z=load(U/'MAIN_VIEW.json')['findings']
        v=gpu([x[2] for x in z.values()])[:,[2,1]].tolist()
        data=dict(zip(z,v,strict=True))
    else:data=run(out)
    finish(out,role,'CUDA_INTEGER',findings=data)

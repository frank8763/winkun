"""First-beat motion from sealed traces. No policy, ground truth or integrator."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from t1247_state import read,route,bases,parents,motion,A,B
import numpy as np,math,itertools
X=R/'t1247_rear_rate'
EPS=1e-10
COLUMNS=['X','Wl','Wr','Fl','Fr','M','P','Fr_minus_Fl']
def sign(x):
    return 1 if x>EPS else -1 if x< -EPS else 0
def timer(l,r,cold):
    goals=[sign(l[-1,0]),sign(r[-1,0])]
    if goals[0]*goals[1]!=-1:return dict(split=False,goals=goals)
    clocks={}
    for key in ('X','Fl','Fr','M','P'):
        j=COLUMNS.index(key)
        if cold:
            q=[i for i in range(1,len(l)) if sign(l[i,j])==goals[0] and sign(r[i,j])==goals[1]]
            first=q[0] if q else None
            stable=None
            for t in reversed(q):
                if t!=(len(l)-1 if stable is None else stable-1):break
                stable=t
        else:
            yes=(l[:,j]*goals[0]>EPS)&(r[:,j]*goals[1]>EPS)
            yes[0]=False
            first=int(np.argmax(yes)) if yes.any() else None
            stable=int(np.flatnonzero(~yes)[-1]+1) if yes[-1] else None
        clocks[key]=[first,stable]
    x,m,p=[clocks[k][1] for k in ['X','M','P']]
    larger=all(abs(v[-1,5])>abs(v[-1,6])+EPS for v in [l,r])
    return dict(split=True,goals=goals,clocks=clocks,larger=larger,
                ok=bool(m is not None and m<=x and (p is None or m<p) and larger))
def fixture(cold):
    result=[]
    for m,p in [([0.,1.,1.,1.],[0.,0.,.1,.2]),([0.,-.5,1.,2.],[0.,1.,-.4,-.2]),([0.,1.,0.,0.],[0.,0.,1.,1.])]:
        a=np.zeros((4,8));a[:,3]=a[:,4]=a[:,5]=m;a[:,6]=p;a[:,0]=a[:,5]+a[:,6]
        result.append(timer(a,-a,cold))
    assert [v['ok'] for v in result]==[True,False,False]
    assert result[0]['clocks']['X']==[1,1] and result[1]['clocks']['M']==[2,2] and result[2]['clocks']['M']==[1,None]
    return result
def target(a):
    # Exact control transform, including the doubled differential around the axle mean.
    v=((1.+a[0])/2)**2*5.
    c=a[1]*math.radians(25)
    if abs(c)<1e-12:return [v,v]
    radius=.6/math.tan(abs(c))
    inside=v*(radius-.27)/radius;outside=v*(radius+.27)/radius
    l,r=(inside,outside) if c>0 else (outside,inside)
    mid=(l+r)/2
    return [min(20.,max(-20.,z)) for z in (mid-(r-l),mid+(r-l))]
def independent(q,a):
    ctrl=target(a)
    parts=[]
    for row in q:
        x,l,r=row[:,0],row[:,1],row[:,2]
        fl=l-np.arange(len(x))*.24*ctrl[0];fr=r-np.arange(len(x))*.24*ctrl[1]
        parts.append(np.column_stack((x,l,r,fl,fr,(fl+fr)*.5,x-(l+r)/2,fr-fl)))
    parts.append(parts[1]-parts[0]);parts.append(parts[3]-parts[2]);parts.append((parts[4]+parts[5])/2)
    return np.stack(parts,axis=1),ctrl
def worker(jobs,cold,out):
    src=bases(cold);m=read(X/(route(cold)+'_MOTION.npy'));tab={}
    for ix,(n,i,T,a) in enumerate(jobs):
        if ix%16==0:resource(out)
        q0,q1,q2,q3=parents(src,i,T+1)
        assert np.array_equal(q0,q1) and np.array_equal(q2,q3)
        assert np.array_equal(m[i,0,:T+1],m[i,1,:T+1]) and np.array_equal(m[i,2,:T+1],m[i,3,:T+1])
        q=np.stack([motion(q0,cold),m[i,0,:T+1],m[i,2,:T+1],motion(q3,cold)])[:,:,[0,2,3]]
        assert np.max(abs(q[:,0]))<1e-10
        tab[i]=independent(q,a) if cold else q
    return tab
def main_tensor(jobs,table):
    import torch as t
    def gpu(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    act=gpu([a for n,i,T,a in jobs])
    v=1.25*(1+act[:,0]).square()
    ratio=.9*t.tan(act[:,1]*math.pi*25/180.)
    ctrl=t.stack((v*(1.-ratio),v*(1.+ratio)),1).clamp(-20.,20.)
    z=gpu(np.stack([np.pad(table[i],((0,0),(0,100-T),(0,0))) for n,i,T,a in jobs])).transpose(1,2)
    w=z[:,:,:,1:];x=z[:,:,:,0]
    track=w-t.arange(101,dtype=t.float64,device='cuda')[None,:,None,None]*.24*ctrl[:,None,None,:]
    d=t.stack((x,w[...,0],w[...,1],track[...,0],track[...,1],track.mean(-1),x-w.mean(-1),
               track[...,1]-track[...,0]),-1)
    W=gpu([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[-1,1,0,0],[0,0,-1,1],[-.5,.5,-.5,.5]])
    arr=W@d
    assert arr.is_cuda and arr.dtype==t.float64 and t.isfinite(arr).all()
    return arr.cpu().numpy(),ctrl.cpu().tolist()
def paired(info,cold):
    names=sorted(info);out=[]
    if cold:
        for a,b in itertools.combinations(names,2):
            l,r=info[a],info[b]
            if (l['k'],l['history'],l['act'][0])==(r['k'],r['history'],r['act'][0]) and l['act'][1]!=r['act'][1]:
                out.append((a,b))
    else:
        groups={}
        for n in names:
            v=info[n];groups.setdefault((v['k'],v['history'],v['act'][0]),[]).append(n)
        for z in groups.values():
            for j,a in enumerate(z):
                out.extend((a,b) for b in z[j+1:] if info[a]['act'][1]!=info[b]['act'][1])
    return sorted(out)
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    base=load(X/(role+'.json'));z=base['records']
    a,b=[load(p/(role+'.json'))['predictions'] for p in (A,B)]
    info={};jobs=[]
    for n in sorted(src['tasks']):
        k,path=src['tasks'][n]
        assert a[n]['ids']==b[n]['ids'] and a[n]['action']==b[n]['action']
        act=a[n]['action']
        assert len(act)==2 and all(math.isfinite(y) and abs(y)<=1. for y in act)
        v=info[n]=dict(history=a[n]['ids'][0],act=act,k=k,valid=n in z)
        if n not in z:continue
        r=z[n];T=min(100,min(r['stops'])-1);i=r['index']
        assert r['ids']==a[n]['ids'] and T>=0 and len(jobs)==i
        v.update(i=i,T=T)
        jobs.append((n,i,T,act))
    assert len(jobs)==610 and len(info)==672
    parts=parallel(out,role,cold,jobs)
    table={i:v for group in parts for i,v in group.items()};assert len(table)==610
    series=np.zeros((610,101,7,8))
    if not cold:d,ctrl=main_tensor(jobs,table)
    for n,i,T,act in jobs:
        if cold:values,targets=table[i]
        else:values,targets=d[i,:T+1],ctrl[i]
        series[i,:T+1]=values
        assert np.max(abs(values[:,4:,0]-values[:,4:,5]-values[:,4:,6]))<=1e-9
        assert np.max(abs(values[:,4:,1:3]-values[:,4:,3:5]))<=1e-9
        info[n].update(target=targets,readout={str(t):values[t,6].tolist() for t in (1,5,10,25,50,100) if t<=T})
    orders={};focus=[]
    for j,(left,right) in enumerate(paired(info,cold)):
        l,r=info[left],info[right]
        row=orders[str(j)]=dict(names=[left,right],history=l['history'],k=l['k'],valid=l['valid'] and r['valid'])
        if not row['valid']:continue
        row['same_fork']=z[left]['fork']==z[right]['fork']
        T=min(l['T'],r['T']);row['T']=T
        if T==100:
            for col,key in [(6,'mean'),(4,'H0'),(5,'H1')]:
                row[key]=timer(series[l['i'],:,col],series[r['i'],:,col],cold)
        if ('/t1109_fork/' in left and '/t1109_fork/' in right and left.startswith('6|')
            and left.endswith('F0010-W0-V1-B1') and right.endswith('F0010-W0-V1-B2')):
            assert row['same_fork'] and T==100
            focus.append(str(j))
    assert len(focus)==1 and len(orders)<=672*671//2
    arrays=save(out,role+'_SERIES',series)
    return dict(records=info,orders=orders,missing=base['missing'],arrays=arrays,labels_read=False,
         focus=focus[0],columns=COLUMNS,samples=sum(4*(T+1) for n,i,T,act in jobs),
         axes='arm,t=0..T,HR00 01 10 11 delta_H0 delta_H1 mean_R,columns; mm, targets rad/s')

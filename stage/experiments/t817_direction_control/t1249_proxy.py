"""Return transfer. Observation packets and sealed forecasts only, no score path."""
from t1178_control import *
from t1240_response import resource,extract
from t1243_geometry import local,forward,yaw
import numpy as np,math
X=R/'t1248_tick_onset'
A=R/'t1242_remainder'
B=R/'t1245_history_slip'
ANGLES=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
def sg(x):
    return int(x>1.e-10)-int(x< -1.e-10)
def cold_terms(q,people,goal,prev,actions,hit,x):
    # Complex coordinates. Only rays which could incur a proximity cost need tracing.
    L=len(q)-1
    pos=q[:,0]+1j*q[:,1]
    dest=complex(*goal)-pos
    ds=abs(dest)
    body=np.exp(-1j*yaw(q[1:]))
    align=np.maximum((body*dest[1:]).real/np.maximum(ds[1:],1.e-15),0.)
    v=np.repeat(np.asarray(actions,dtype='f4'),100,axis=0)[:L]
    ratio=(.5+.5*v[:,0].astype(float))**2
    smooth=((v-np.concatenate((np.asarray([prev],dtype='f4'),v[:-1])))**2).sum(1)
    near=np.full(L,6.)
    rays=np.exp(-1j*ANGLES)
    for traj in people.transpose(1,0,2):
        c=(traj[:,0]+1j*traj[:,1]-pos[1:])*body-.48
        keep=abs(c)<=.501
        z=c[keep,None]*rays
        dist=z.real-np.sqrt(np.maximum(0.,.22**2-z.imag**2))
        near[keep]=np.minimum(near[keep],np.min(np.where((abs(z.imag)<=.22)&(dist>0),dist,6.),axis=1))
    def prog(d):return [80*min(.02,max(-.02,a-b)) for a,b in zip(d,d[1:])]
    p=prog(ds)
    a=math.fsum(p[:100])
    b=a if x is None else math.fsum(prog(np.hypot(goal[0]-x*.001,goal[1]-q[:101,1])))
    ten=[math.fsum(p),.03*math.fsum(ratio*align),-.005*math.fsum(ds[1:]),-.005*L,0.,
         -12.*int(hit),-.25*math.fsum(np.maximum(0.,1.-near/.28)**2),-.005*math.fsum(smooth),0.,
         -.02*int(np.sum(ratio[:L-int(hit)]<.04))]
    return ten,[a,b],[math.fsum(ten),math.fsum(ten+[b,-a])]
def main_terms(q,people,goal,prev,actions,hit,x,device='cuda'):
    import torch as t
    def g(y):return t.as_tensor(y,dtype=t.float64,device=device)
    L=len(q)-1
    obs=g(q);p=obs[:,:2]
    w,i,j,k=obs[1:,3:7].T
    theta=t.atan2(2*(w*k+i*j),1.-2*(j*j+k*k))
    c,s=theta.cos(),theta.sin()
    ctr=g(people)-p[1:,None,:]
    u,v=ctr.unbind(-1)
    xx=(c[:,None]*u+s[:,None]*v-.48).unsqueeze(-1)
    yy=(c[:,None]*v-s[:,None]*u).unsqueeze(-1)
    ang=g(ANGLES);cs=ang.cos();sn=ang.sin()
    delta=.22**2-(xx*sn-yy*cs).square()
    ray=xx*cs+yy*sn-t.sqrt(delta.clamp_min(0.))
    dist=t.where((delta>=0)&(ray>0),ray,6.).amin((1,2))
    d=g(goal)-p
    length=t.linalg.vector_norm(d,dim=1)
    align=((d[1:,0]*c+d[1:,1]*s)/length[1:].clamp_min(1.e-15)).relu()
    a=g(np.vstack([prev,actions])).float()
    idx=t.arange(L,device=device)//100
    cmd=a[1:][idx]
    rat=(cmd[:,0].double()+1).square()/4
    before=t.cat([a[:1],cmd[:-1]],0)
    movement=(cmd-before).square().sum(1).double()
    col=t.zeros_like(rat);col[-1]=int(hit)
    tmp=t.zeros_like(rat)
    step=-80*t.diff(length).clamp(-.02,.02)
    ten=t.stack([step,.03*align*rat,-.005*length[1:],tmp-.005,tmp,-12*col,
        -.25*(1.-dist/.28).relu().square(),-.005*movement,tmp,-.02*((rat<.04)&(col==0)).double()]).sum(1)
    old=step[:100].sum();new=old
    if x is not None:
        moved=t.stack([g(x)/1000,p[:101,1]],1)
        new=-80*t.diff(t.linalg.vector_norm(moved-g(goal),dim=1)).clamp(-.02,.02).sum()
    y=t.cat([ten,t.stack([old,new,ten.sum(),ten.sum()+(new-old)])]).tolist()
    return y[:10],y[10:12],y[12:]
def fixture(cold):
    samples=[]
    for length,contact in [(99,True),(100,False),(101,True)]:
        q=np.zeros((length+1,13));q[:,3]=1.;q[:,0]=np.arange(length+1)*.001
        q[1:,0]+=.031
        centers=np.zeros((length,2,2));centers[:,:,0]=.86;centers[:,1,1]=2.
        x=None if length<100 else q[:101,0].copy()*900
        args=q,centers,[5.,0.],[0.,0.],[[-.9,.3],[.6,.2]],contact,x
        ten,p,g=cold_terms(*args) if cold else main_terms(*args,device='cpu')
        assert abs(p[0]-80*(.02+.001*(min(100,length)-1)))<1e-10
        assert (p[1]==p[0])==(length<100) and (ten[5]==-12.)==contact and ten[6]<0
        assert abs(g[1]-g[0]-p[1]+p[0])<1e-10
        samples.append([ten,p,g])
    return samples
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    arr=np.load(A/(tag+'.npy'),allow_pickle=False,mmap_mode='r')
    xx=np.load(X/(tag+'_SERIES.npy'),allow_pickle=False,mmap_mode='r')
    rows={}
    for t,(n,k,path,i,T,z) in enumerate(jobs):
        if t%12==0:resource(out)
        with (ROOT/path/'decisions.jsonl').open('rb') as stream:seq,act,ids=extract(stream,k,cold)
        assert z['ids']==ids and act.tolist()==z['action']
        h=z['readout']['stop'];hit=any(z['readout']['hit'])
        assert 0<h<=1800-100*k and (hit or h==1800-100*k)
        assert T<=h and len(z['subsequent'])*100+100>=h
        q,_=local(arr[i,:h+1],None,cold)
        assert np.max(abs(q[:T+1,0]*1000-xx[i,:T+1,0,0]))<1e-9
        x=xx[i,:101,1,0].copy() if T==100 else None
        inputs=(q,forward(z['people'],h,cold),10*seq[5,51:53],seq[5,117:119],
                [z['action']]+z['subsequent'],hit,x)
        rows[n]=cold_terms(*inputs) if cold else inputs
    return rows
def safety(r,cold):
    h=r['stop']
    pair=[r['minimum'] if h<=300 else r['prefix']['minimum'],r['minimum']]
    if cold:
        d=[min(50.,max(0.,50.-min(row))) for row in pair]
    else:d=np.clip(50-np.amin(pair,axis=1),0.,50.).tolist()
    assert abs(d[1]-r['D'])<=1e-9
    if h<300 and min(pair[0])>=50.:d[0]=None
    return dict(mm=pair,D=d,stop=h,hit=r['hit'],first=r['first'])
def diff(a,b,cold):
    if cold:return [y-x for x,y in zip(a,b,strict=True)]
    return np.diff([a,b],axis=0)[0].tolist()
def contrast(rec,names,cold):
    a,b=[rec[n] for n in names]
    v=dict(names=names,valid=a['valid'] and b['valid'])
    if not v['valid']:return v
    v['complete']=a['complete'] and b['complete']
    for col in ('P1','G','X','ten'):
        if col=='X' and not v['complete']:continue
        v[col]=diff(a[col],b[col],cold)
        if col!='ten':v[col+'_order']=[sg(y) for y in v[col]]
    v['D']=[];v['D_order']=[]
    for x,y in zip(a['bounds'],b['bounds']):
        d=[u-z if u is not None and z is not None else None for u,z in zip(x['D'],y['D'])] if cold else [
            None if i is None or j is None else float(np.subtract(i,j)) for i,j in zip(x['D'],y['D'])]
        v['D'].append(d);v['D_order'].append([sg(j) if j is not None else None for j in d])
    v['horizon']=[a['bounds'][0]['stop'],b['bounds'][0]['stop']]
    assert abs(v['G'][1]-v['G'][0]-v['P1'][1]+v['P1'][0])<1e-9
    return v
def forecast(src,out,role,parallel):
    cold=role=='FORECAST';file=role+'.json'
    base=load(X/file);a,b=[load(t/file) for t in (A,B)]
    assert not any(u['labels_read'] for u in (base,a,b))
    assert a['order']==b['order']
    xx=np.load(X/(role+'_SERIES.npy'),allow_pickle=False,mmap_mode='r')
    jobs=[];rec={}
    for n,(k,path) in src['tasks'].items():
        v=base['records'][n];z,w=[r['predictions'][n] for r in (a,b)]
        assert v['k']==k and v['act']==z['action']==w['action'] and z['ids']==w['ids'] and z['ids'][0]==v['history']
        r=rec[n]=dict(k=k,ids=z['ids'],valid=v['valid'],action=v['act'])
        assert v['valid']==(z['readout'] is not None)==(w['readout'] is not None)
        if not v['valid']:continue
        i,T=v['i'],v['T'];assert a['order'][i]==n
        r.update(complete=T==100,bounds=[safety(u['readout'],cold) for u in (z,w)])
        if T==100:r['X']=xx[i,100,:2,0].tolist()
        jobs.append((n,k,path,i,T,z))
    assert len(jobs)==610
    pieces=parallel(out,role,cold,jobs)
    table={n:v for part in pieces for n,v in part.items()}
    for j,(n,k,path,i,T,z) in enumerate(jobs):
        if j%32==0:resource(out)
        ten,first,totals=table[n] if cold else main_terms(*table[n])
        assert abs(math.fsum(ten)-totals[0])<1e-9 and (T==100 or first[0]==first[1])
        rec[n].update(ten=ten,P1=first,G=totals)
    pairs={}
    for key,v in base['orders'].items():
        r=pairs[key]=contrast(rec,v['names'],cold)
        assert r['valid']==v['valid'] and r.get('complete',False)==(v.get('T')==100)
        r.update(history=v['history'],k=v['k'])
    fixed={key:contrast(rec,names,cold) for key,names in src['pairs'].items()}
    counts=dict(steps=sum(r['bounds'][0]['stop'] for r in rec.values() if r['valid']),
                revised=sum(r.get('complete',False) for r in rec.values()),
                complete_pairs=sum(r.get('complete',False) for r in pairs.values()),
                missing=sum(not r['valid'] for r in pairs.values()))
    assert counts['steps']<=610*1300 and counts['revised']<=610
    return dict(records=rec,orders=pairs,registered=fixed,counts=counts,labels_read=False,
                device='CPU independent' if cold else 'CUDA float64')

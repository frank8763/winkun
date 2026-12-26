"""Survival clock and nonlinear proximity decomposition. Observation packets and sealed forecasts only, no score path."""
from t1178_control import *
from t1240_response import resource,extract
from t1243_geometry import local,forward,yaw
import numpy as np,math
X=R/'t1249_return_transfer'
A=R/'t1242_remainder'
B=R/'t1245_history_slip'
ANGLES=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
def sg(x):
    return int(x>1.e-10)-int(x< -1.e-10)
def cold_terms(q,people,goal,prev,actions,hit):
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
    col=np.zeros(L);col[-1]=-12.*int(hit)
    prox=-.25*np.maximum(0.,1.-near/.28)**2
    stalled=(ratio<.04)&(col==0)
    rest=.03*ratio*align-.005*ds[1:]-.005+col-.005*smooth.astype(float)-.02*stalled
    return np.column_stack((p,prox,rest,col))
def main_terms(q,people,goal,prev,actions,hit,device='cuda'):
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
    prox=-.25*(1.-dist/.28).relu().square()
    other=t.stack([.03*align*rat,-.005*length[1:],tmp-.005,-12*col,
         -.005*movement,-.02*((rat<.04)&(col==0)).double()]).sum(0)
    y=t.stack([step,prox,other,-12*col],1)
    assert y.dtype==t.float64 and (device=='cpu' or y.is_cuda)
    return y.cpu().numpy()
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    pose=[np.load(t/(tag+'.npy'),allow_pickle=False,mmap_mode='r') for t in (A,B)]
    results={}
    for j,(n,k,f,i,ab) in enumerate(jobs):
        if j%10==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as fd:seq,act,ids=extract(fd,k,cold)
        traces=[]
        for qpos,r in zip(pose,ab):
            assert ids==r['ids'] and act.tolist()==r['action']
            z=r['readout'];h=z['stop'];hit=any(z['hit'])
            assert 0<h<=1800-k*100 and (h==1800-k*100 or hit)
            q,_=local(qpos[i,:h+1],None,cold)
            data=(q,forward(r['people'],h,cold),seq[-1,51:53]*10,seq[-1,117:119],
                  [r['action']]+r['subsequent'],hit)
            traces.append(cold_terms(*data) if cold else data)
        results[n]=traces
    return results
def total(y,cold):
    if cold:return [math.fsum(c) for c in y.T]
    return np.sum(y,axis=0).tolist()
def arm_case(z,y,cold):
    stop=z['stop'];hit=z['hit']
    assert len(y)==stop and np.isfinite(y).all() and all(i in (0,stop) for i in hit)
    values=total(y,cold)
    if cold:
        G=math.fsum(values[:3]);safe=not any(hit) and min(z['minimum'])>=50.
        ev='both' if all(hit) else 'front' if hit[0] else 'rear' if hit[1] else 'none'
    else:
        G=float(np.sum(y[:,:3]));safe=bool(max(hit)==0 and np.all(np.asarray(z['minimum'])>=50.))
        ev=['none','front','rear','both'][int(hit[0]>0)+2*int(hit[1]>0)]
    return dict(stop=stop,safe=safe,event=ev,G=G,mm=z['minimum'],sums=values)
def split(a,b,x,y,cold):
    T=min(len(x),len(y));L=[len(x),len(y)]
    if cold:
        common=[math.fsum(v)-math.fsum(u) for u,v in zip(x[:T].T,y[:T].T)]
        tail=[math.fsum(v)-math.fsum(u) for u,v in zip(x[T:].T,y[T:].T)]
        direction=(int(b['safe'])-int(a['safe'])) or (int(a['event']!='none')-int(b['event']!='none'))
        dc=math.fsum(common[:3]);dt=math.fsum(tail[:3]);g=dc+dt
        prox=common[1]+tail[1];opposed=direction*sg(g)<0
        clock=bool(opposed and L[0]!=L[1] and direction*sg(dc)>0)
        near=bool(opposed and L[0]==L[1] and direction*sg(g-prox)>0)
    else:
        common=(y[:T]-x[:T]).sum(0).tolist()
        tail=(y[T:].sum(0)-x[T:].sum(0)).tolist()
        direction=(1 if b['safe'] else -1) if b['safe']!=a['safe'] else sg(b['sums'][3]-a['sums'][3])
        g=b['G']-a['G'];dc=sum(common[:3]);dt=sum(tail[:3])
        prox=b['sums'][1]-a['sums'][1]
        opposed=g*direction< -1.e-10
        clock=bool(opposed and dt!=0. and T<max(L) and dc*direction>1.e-10)
        near=bool(opposed and T==max(L) and (g-prox)*direction>1.e-10)
    assert abs(g-b['G']+a['G'])<1e-9 and abs(dc+dt-g)<1e-9
    return dict(length=L,common_terms=common,tail_terms=tail,common=dc,tail=dt,G=g,prox=prox,
       side=sg(len(y)-len(x)),s=direction,conflict=opposed,clock=clock,near=near,
       G_dir=sg(g),clearance=[a['mm'],b['mm']],events=[a['event'],b['event']])
def fixture(cold):
    results=[]
    for n,m,ca,cb in [(99,101,True,False),(100,100,False,False),(101,99,False,True)]:
        batch=[]
        for j,(L,hit) in enumerate([(n,ca),(m,cb)]):
            q=np.zeros((L+1,13));q[:,3]=1.;q[:,0]=(.001+j*.00001)*np.arange(L+1)
            people=np.zeros((L,2,2));people[:,:,0]=.87 if j else 3.
            args=q,people,[4.,0.],[0.,0.],[[.1,.2],[.2,.3]],hit
            y=cold_terms(*args) if cold else main_terms(*args,device='cpu')
            gap=[0.,55.] if hit else ([49.,64.] if j==0 and n==m else [50.,61.])
            info=arm_case(dict(stop=L,hit=[L if hit else 0,0],minimum=gap),y,cold)
            batch.append((info,y))
        (a,x),(b,y)=batch
        r=split(a,b,x,y,cold)
        assert r['s']==(1 if n<=m else -1) and r['side']==sg(m-n)
        assert r['common_terms'][3]==12.*(int(ca)-int(cb))
        results.append(r)
    assert results[1]['conflict'] and results[1]['near']
    return results
def cross(v,cold):
    if cold:return (v[3]-v[2])-(v[1]-v[0])
    return float(np.diff(np.diff(np.asarray(v).reshape(2,2),axis=1).ravel())[0])
def forecast(src,out,role,parallel):
    cold=role=='FORECAST';file=role+'.json'
    base=load(X/file);ab=[load(dir/file) for dir in (A,B)]
    assert not any(d['labels_read'] for d in [base]+ab) and ab[0]['order']==ab[1]['order']
    jobs=[];rec={}
    for n,(k,f) in sorted(src['tasks'].items()):
        row=base['records'][n]
        r=rec[n]=dict(k=k,valid=row['valid'],history=row['ids'][0],action=row['action'])
        sources=[p['predictions'][n] for p in ab]
        assert all(w['ids']==row['ids'] and w['action']==row['action'] and
                   (w['readout'] is not None)==r['valid'] for w in sources)
        if not r['valid']:continue
        i=len(jobs);assert ab[0]['order'][i]==n
        jobs.append((n,k,f,i,sources))
    assert len(jobs)==610
    table={n:v for piece in parallel(out,role,cold,jobs) for n,v in piece.items()}
    steps=[0,0]
    for n,k,f,i,sources in jobs:
        if i%20==0:resource(out)
        v=rec[n]['versions']=[]
        if not cold:table[n]=[main_terms(*a) for a in table[n]]
        for j,x in enumerate(table[n]):
            v.append(arm_case(sources[j]['readout'],x,cold));steps[j]+=len(x)
        assert abs(v[0]['G']-base['records'][n]['G'][0])<1e-9
    def paired(row):
        l,r=row['names'];a,b=rec[l],rec[r]
        assert a['history']==b['history'] and a['k']==b['k']
        res=dict(names=[l,r],history=a['history'],k=a['k'],valid=row['valid'],complete=row.get('complete',False))
        if res['valid']:
            res['versions']=[split(a['versions'][j],b['versions'][j],table[l][j],table[r][j],cold) for j in (0,1)]
            res['C']=row['G'][1]
            assert abs(res['versions'][0]['G']-row['G'][0])<1e-9
        return res
    orders={i:paired(v) for i,v in base['orders'].items()}
    registered={i:paired(v) for i,v in base['registered'].items()}
    groups={}
    for key,(l,r) in src['pairs'].items():
        if key.startswith(('F6:','N6:')):
            g,i=key.rsplit('-B',1)
            groups.setdefault(g,{})[int(i)]=r
    squares={}
    for key,group in groups.items():
        names=[group[i] for i in range(1,5)]
        assert len({(rec[n]['k'],rec[n]['history']) for n in names})==1
        act=[rec[n]['action'] for n in names]
        assert act[0][0]==act[1][0]<act[2][0]==act[3][0] and act[0][1]==act[2][1]>act[1][1]==act[3][1]
        v=squares[key]=dict(names=names,valid=all(rec[n]['valid'] for n in names))
        if v['valid']:
            v['G']=[cross([rec[n]['versions'][j]['G'] for n in names],cold) for j in (0,1)]
            v['C']=cross([base['records'][n]['G'][1] for n in names],cold)
            v['order']=[sg(g) for g in v['G']]
    assert max(steps)<=610*1300 and len(squares)==64
    return dict(records=rec,orders=orders,registered=registered,squares=squares,
        counts=dict(arms=len(jobs),ticks=steps,interactions=len(squares),valid_squares=sum(v['valid'] for v in squares.values())),
        labels_read=False,device='CPU' if cold else 'float64 CUDA')

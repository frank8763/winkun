"""Latest visible observations and sealed T1245/T1250 forecasts only."""
from t1178_control import *
from t1240_response import resource,extract
from t1243_geometry import local,forward
from t1246_cross import save
import numpy as np,math
B=R/'t1245_history_slip'
X=R/'t1250_segment_risk'
AZ=np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32).astype(float)
def sg(x):return int(x>1e-10)-int(x< -1e-10)
def cold_rays(q,p,rays=False):
    # Rotate relative centers into the sensor frame and then into each beam.
    w,i,j,k=q[:,3:7].T
    rot=np.exp(-1j*np.arctan2(2*(w*k+i*j),1.-2*(j*j+k*k)))
    z=((p[:,:,0]+1j*p[:,:,1])-(q[:,0]+1j*q[:,1])[:,None])*rot[:,None]-.48
    depth=abs(z).min(1)-.22
    active=np.ones(len(q),dtype=bool) if rays else depth<=.281
    v=z[active,:,None]*np.exp(-1j*AZ)
    h=.22**2-v.imag**2;root=np.sqrt(np.maximum(h,0.))
    low=v.real-root;high=v.real+root
    before=np.where((h>=0)&(low>0),low,6.)
    after=np.where((h>=0)&(low>=0),low,np.where((h>=0)&(high>=0),high,6.))
    if rays:return after.min(1)
    y=np.zeros((len(q),3));y[:,2]=depth
    for j,d in enumerate((before,after)):
        y[active,j]=-.25*np.maximum(0.,1.-d.min((1,2))/.28)**2
    return y
def tensor_rays(q,p,rays=False):
    import torch as t
    dev='cpu' if rays else 'cuda'
    def gpu(z):return t.as_tensor(z,dtype=t.float64,device=dev)
    v=gpu(q);a,b,c,d=v[:,3:7].T
    nx=1.-2*(c*c+d*d);ny=2*(a*d+b*c)
    inv=t.rsqrt(nx.square()+ny.square())
    ex=(nx*inv)[:,None];ey=(ny*inv)[:,None]
    u,w=(gpu(p)-v[:,None,:2]).unbind(2)
    x=u*ex+w*ey-.48;y=w*ex-u*ey
    az=gpu(AZ)
    along=x[...,None]*az.cos()+y[...,None]*az.sin()
    radius2=x.square()+y.square()
    h=along.square()-(radius2-.0484)[...,None]
    disc=t.sqrt(h.clamp_min(0.))
    lo=along-disc;hi=along+disc
    first=t.where((lo>0)&(h>=0),lo,6.)
    roots=t.stack((lo,hi),-1)
    second=t.where((roots>=0)&(h[...,None]>=0),roots,6.).amin(-1)
    if rays:return second.amin(1).numpy()
    best=t.stack([first,second],3).amin((1,2))
    cost=-.25*((.28-best)/.28).clamp_min(0.).square()
    val=t.cat([cost,radius2.min(1).values.sqrt()[:,None]-.22],1)
    assert val.is_cuda and val.dtype==t.float64
    return val.cpu().numpy()
def fixture(cold):
    import mujoco as m
    assert m.__version__=='3.9.0'
    qs=np.zeros((3,13));qs[:,3]=1.
    obs=np.zeros((3,2,2));obs[:,0,0]=[.78,.48,.58];obs[:,1]=obs[:,0]
    z=cold_rays(qs,obs,True) if cold else tensor_rays(qs,obs,True)
    if cold:
        for row,people in zip(z,obs):
            origin=np.array([.48,0.,.36]);center=np.r_[people[0],.36]
            for y,rad in zip(row,AZ):
                d=m.mju_rayGeom(center,np.eye(3).ravel(),np.array([.22,.7,0.]),origin,
                      np.array([math.cos(rad),math.sin(rad),0.]),m.mjtGeom.mjGEOM_CYLINDER)
                assert abs(y-(d if d>=0 else 6.))<1e-9
    assert np.max(abs(z[1]-.22))<1e-10 and z[2].max()<.321 and z[0].max()==6.
    return z.tolist()
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    poses=np.load(B/(tag+'.npy'),allow_pickle=False,mmap_mode='r')
    results={}
    for j,(i,n,k,f,r) in enumerate(jobs):
        if j%15==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as stream:seq,act,ids=extract(stream,k,cold)
        assert ids==r['ids'] and act.tolist()==r['action']
        T=r['readout']['stop']
        assert 0<T<=1800-k*100
        q,_=local(poses[i,:T+1],None,cold)
        p=forward(r['people'],T,cold)
        results[n]=cold_rays(q[1:],p) if cold else (q[1:].copy(),p)
    return results
def contrast(names,rec,cold):
    vals=np.array([rec[n]['delta'] for n in names])
    if cold:return float(vals[1]-vals[0]) if len(vals)==2 else math.fsum([vals[0],-vals[1],-vals[2],vals[3]])
    return float(vals@np.array([-1.,1.] if len(vals)==2 else [1.,-1.,-1.,1.]))
def forecast(src,out,role,parallel):
    cold=role=='FORECAST';f=role+'.json'
    original=load(X/f);prior=load(B/f)
    assert not (original['labels_read'] or prior['labels_read'])
    jobs=[];rec={}
    for n,(k,folder) in sorted(src['tasks'].items()):
        z=prior['predictions'][n];u=original['records'][n]
        assert u['history']==z['ids'][0] and u['action']==z['action'] and u['k']==k
        r=rec[n]=dict(k=k,valid=u['valid'],ids=z['ids'])
        if not u['valid']:continue
        i=len(jobs);assert prior['order'][i]==n
        jobs.append((i,n,k,folder,z))
    assert len(jobs)==610
    table={n:v for part in parallel(out,role,cold,jobs) for n,v in part.items()}
    arr=np.zeros((610,1300,3))
    for i,n,k,folder,z in jobs:
        if i%24==0:resource(out)
        ref=original['records'][n]['versions'][1];L=ref['stop']
        y=table[n] if cold else tensor_rays(*table[n])
        assert y.shape==(L,3)
        arr[i,:L]=y
        old,new=[math.fsum(v) for v in y[:,:2].T] if cold else y[:,:2].sum(0).tolist()
        assert abs(old-ref['sums'][1])<1.e-9 and np.max(y[:,1]-y[:,0])<1e-9
        inside=y[:,2]<0.;changed=np.abs(y[:,1]-y[:,0])>1e-10
        rec[n].update(i=i,T=L,old=old,new=new,delta=new-old,inside=int(inside.sum()),changed=int(changed.sum()),
            outside_changed=int((changed&(y[:,2]>1e-10)).sum()),min_depth=float(y[:,2].min()),G=[ref['G'],ref['G']+(new-old)],
            event=ref['event'],safe=ref['safe'])
    def pair(v):
        r=dict(names=v['names'],valid=v['valid'],complete=v['complete'])
        if not v['valid']:return r
        q=v['versions'][1];l,t=[rec[n] for n in v['names']]
        T=min(l['T'],t['T']);a,b=[arr[w['i'],:T,:2] for w in (l,t)]
        if cold:
            dc=math.fsum(b[:,1]-b[:,0])-math.fsum(a[:,1]-a[:,0])
        else:dc=float(np.diff((b-a).sum(0))[0])
        delta=contrast(v['names'],rec,cold)
        G=q['G']+delta;prox=q['prox']+delta;common=q['common']+dc;s=q['s']
        assert abs(G-t['G'][1]+l['G'][1])<1e-9
        conflict=sg(G)*s<0
        r.update(G=[q['G'],G],prox=[q['prox'],prox],s=s,common=[q['common'],common],
          conflict=[q['conflict'],conflict],clock=[q['clock'],conflict and l['T']!=t['T'] and sg(common)*s>0],
          near=[q['near'],conflict and l['T']==t['T'] and sg(G-prox)*s>0],delta=delta)
        return r
    sets={j:{k:pair(v) for k,v in original[j].items()} for j in ('orders','registered')}
    squares={}
    for key,v in original['squares'].items():
        ns=v['names'];r=squares[key]=dict(valid=v['valid'],names=ns)
        if not r['valid']:continue
        assert len({(rec[n]['k'],rec[n]['ids'][0]) for n in ns})==1
        delta=contrast(ns,rec,cold);old=v['G'][1];r.update(G=[old,old+delta],delta=delta)
    counts={k:sum(r[k] for r in rec.values() if r['valid']) for k in ['inside','changed','outside_changed','T']}
    counts.update(arms_inside=sum(v.get('inside',0)>0 for v in rec.values()),arms_changed=sum(v.get('changed',0)>0 for v in rec.values()))
    assert counts['T']==545954 and counts['outside_changed']==0
    return dict(**sets,squares=squares,records=rec,labels_read=False,counts=counts,
                arrays=save(out,role+'_RAYS',arr),columns=['entry_only','nearest_nonnegative','signed_origin_depth_m'])

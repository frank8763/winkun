"""Bounded multi-person trial with first-choice / refresh and forecast ablations."""
import t927_trio as w
from t927_trio import *
import t928_forecast as f
import t929_frozen as frozen
import t931_pool as pool
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t931_refresh'
AUTH=base.DOC/'T931_REFRESH_AUTHORIZATION.json'
PROTO=base.DOC/'T931_REFRESH_PROTOCOL.md'
ROLES=['prepare','zero','verify','probe','screen','round1','round2','test','audit','close']
pilot.OUT=w.OUT=OUT;pilot.AUTH=w.AUTH=AUTH;w.HERE=HERE
ARMS=['holdCV','holdNN','liveCV','liveNN','safeNN']
def cards():
    result={}
    for g,(a,b,dist,front,rear,tau) in enumerate([
        (-2.414,1.715,2.64,2.06,-.14,12.1),(-3.432,-.733,2.69,2.11,-.075,12.6),
        (-2.697,-1.385,2.71,2.09,-.085,12.3),(-2.928,.944,2.74,2.08,-.08,12.4)]):
        for i,s in enumerate([1,-1]):
            for m,kind in enumerate(['speed','stop','turn','away']):
                x=a-.14*i-.033*m;y=b+.31*i+.037*m
                org=[[x+front,y+s*2.10],[x-.54,y-s*1.97],[x+3.19,y+s*2.99]]
                # Two front/rear streams; independent third course starts turning after 7 s.
                v=(rear+.54)/tau
                paths=[
                    [[5.,0.,-s*.14],[tau,0.,-s*1.40/(tau-5.)],[32.,0.,-s*.18]],
                    [[tau,v,s*1.97/tau],[22.,v,s*.15]],
                    [[7.,0.,-s*.13],[14.,.03,-s*.16],[34.,0.,-s*.15]]]
                if kind=='stop':
                    paths[1]=[[5.,v,s*.18],[7.,0.,0.],[tau+1.,v*tau/(tau-6.),s*1.07/(tau-6.)],[22.,v,s*.16]]
                if kind=='turn':
                    paths[1]=[[5.,0.,s*.16],[tau,(rear+.54)/(tau-5.),s*1.17/(tau-5.)],[22.,.04,s*.16]]
                if kind=='away':
                    paths[1]=[[3.,v,s*.16],[20.,-.035,-s*.14]]
                result[str(g)+str(i)+kind]=dict(pose=[x,y,0.],goal=[x+dist,y],limit=p.CAP,org=org,paths=paths,radii=[.258,.265,.24])
    return result
def tracks(c):
    h=np.zeros((1,5,5));h[0,:3,:2]=c['org'];h[0,:3,4]=c['radii']
    h[0,3:,:2]=[[39.,36.],[42.,36.]];h[0,3:,4]=.25
    a=np.tile(h[:,:,:2],(p.CAP+1,1,1));ts=np.arange(p.CAP+1)*.002
    for person,path in enumerate(c['paths']):
        last=0.
        for until,vx,vy in path:
            assert last<until and math.hypot(vx,vy)<.32
            a[:,person]+=np.clip(ts-last,0.,until-last)[:,None]*[vx,vy]
            last=until
    for i,j in [(0,1),(0,2),(1,2)]:assert np.linalg.norm(a[:,i]-a[:,j],axis=1).min()>sum(h[0,[i,j],4])
    return h,a
w.tracks=tracks
def register():
    assert not OUT.exists() and not AUTH.exists()
    for n in ['t928_trial','t929_panel','t930_crowd']:t.check_receipt(fixed.RUNS/n/'LOCAL_READBACK.json')
    prev=frozen.train
    d=l.y.provenance(cards(),[l.y.AUTH,l.AUTH]+[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in ['920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO','928_TRIAL']])
    for path in [HERE,PROTO,p.HERE,l.HERE,old.HERE,Path(w.__file__),Path(f.__file__),Path(frozen.__file__),Path(pool.__file__),Path(l.policy.__file__),Path(mem.__file__),prev/'LOCAL_READBACK.json',prev/'audit/RESULT.json',prev/'fit/RESULT.json',prev/'learn2/RESULT.json']:
        d['inputs'][base.pin(path)]=fixed.sha(path)
    for c in d['cards'].values():tracks(c)
    d.update(roles=ROLES,maximum=144*p.CAP,theta=read(base.DOC/'T928_TRIAL_AUTHORIZATION.json')['theta'],arms=ARMS)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered',d['min_gap'])
def config(arm,cal):
    baseline=arm.replace('safe','live')
    return dict(theta=cal['theta'],gain=cal['gain'],refresh=baseline.startswith('live'),cv=arm.endswith('CV'),
        forecast=read(frozen.train/'fit/RESULT.json')['weights'],actor=read(frozen.train/'learn2/RESULT.json')['NN']['actor'])
class Actor(old.Actor):
    def __init__(self,L,arm,model,c,cal):
        self.probe=arm=='straight'
        if arm=='T917' or self.probe:
            super().__init__(L,'T917',model,c,dict(theta=2.));return
        self.q=frozen.make(L,cal['theta']) if arm=='prior' else pool.make(L,config(arm,cal))
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        base.set_stream(self.q,None)
    def command(self,k,x,pose,centers):
        if self.probe:return np.array([-1. if 44<=k<80 else 1.,0.],dtype='f4')
        return super().command(k,x,None,None)
w.Actor=Actor
def metrics(ep,c,row):
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
    idx=np.arange(len(a));xy=a[:,:2]
    slow=(idx>=500)&(np.linalg.norm(xy-xy[np.maximum(0,idx-500)],axis=1)<.025)
    recovery=None
    if slow.any():
        start=int(slow.argmax())
        after=np.flatnonzero((idx>start)&(np.linalg.norm(xy-xy[start],axis=1)>.10))
        if len(after):recovery=(int(after[0])-start)*.002
    return dict(exposure=pool.exposure(a,p.CAP),stopped_hit=bool(row['contacts'] and slow[-1]),stopped_s=float(slow.sum()*.002),recovery=recovery)
w.metrics=metrics
def prior(role):
    if role=='round1':return {a:dict(gain=[0.]*4,dual=1.,penalty=float(a=='safeNN')) for a in ARMS}
    return end('round1' if role=='round2' else 'round2')['update']
def jobs(d,role):
    g=['probe','round1','round2','test'].index(role)
    keys=sorted(k for k in d['cards'] if k[0]==str(g))
    if role=='probe':return [(k,arm,dict(theta=d['theta'])) for arm in ['prior','straight'] for k in keys]
    par=prior(role)
    if role=='test':return [(k,a,dict(theta=d['theta'],gain=par[a]['gain'] if a in par else [0.]*4)) for a in ['prior',*ARMS] for k in keys]
    out=[];eps=1. if g==1 else .5
    keys=[k for k in keys if int(k[1])==(int(k.endswith('turn') or k.endswith('stop'))+g)%2]
    assert len(keys)==4
    for a in ARMS:
        for k,direction in zip(keys,dirs(),strict=True):
            for sign in [-1,1]:
                out.append((k,a,dict(theta=d['theta'],gain=(np.array(par[a]['gain'])+sign*eps*direction).tolist())))
    return out
w.jobs=jobs
def dirs():return np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)
def update(rows,role,cold=False):
    before=prior(role);result={};eps,rate=(1.,.90) if role=='round1' else (.5,.45)
    for a in ARMS:
        rr=[r for r in rows if r['arm']==a];assert len(rr)==8
        bad=np.array([int(r['outcome'] in ['collision','boundary']) for r in rr]);expo=np.array([r['exposure'] for r in rr])
        lam=max(0.,before[a]['dual']+bad.mean()-1/24)
        pen=max(0.,before[a]['penalty']+expo.mean()-.05) if a=='safeNN' else 0.
        values=np.array([dict(arrival=1.,collision=-1.,boundary=-1.,timeout=-.5)[r['outcome']]-.1*r['steps']/p.CAP for r in rr])-lam*bad-pen*expo
        delta=(values[1::2]-values[::2])/(2*eps)
        gradient=np.linalg.solve(dirs(),delta) if cold else delta@dirs()/4
        gain=np.clip(np.asarray(before[a]['gain'])+rate*gradient,-1.4,1.4)
        result[a]=dict(dual=float(lam),penalty=float(pen),gain=gain.tolist(),gradient=gradient.tolist())
    return result
def check(L,role,j,row,job,proof,d):
    key,arm,cal=job
    ep=OUT/role/f'slot{j%8}'/str(j//8);c=d['cards'][key]
    assert end(f'{role}/slot{j%8}')[str(j//8)]==row==read(ep/'DONE.json')
    assert read(ep/'ATTEMPT.json')==dict(key=key,arm=arm,cal=cal,cap=p.CAP)
    assert (row['key'],row['arm'],row['cal'])==job
    for fn,h in row['hashes'].items():assert fixed.sha(ep/fn)==h
    with np.load(ep/'trace.npz') as f:z=dict(f)
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17);n=len(a)
    assert 0<n<=p.CAP and n==row['steps'] and n*.002==row['seconds'] and (ep/'steps.u8').read_bytes()==b'1'*n
    assert np.isfinite(a).all() and not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
    assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6]) and bool(a[-1,5])==(n==p.CAP)
    assert np.array_equal(np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20,a[:,4])
    assert bool(a[-1,3])==bool(row['contacts']) and set(row['contacts'])<=set(p.NAMES[:3])
    assert np.array_equal(z['last'],a[-1,:3]) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
    assert len(z['actions'])==len(z['poses'])==len(z['states'])==row['decisions']==(n+99)//100
    v=proof[key]['reset']
    assert fixed.reset_values(z['states'][0],z['initial'],v['scene_sha256'],z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
    assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
    assert row['outcome']==next(v for v,m in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,m])
    h,centers=tracks(c)
    assert np.array_equal(centers[1:n+1].reshape(n,10),a[:,7:])
    u,b=np.nonzero(z['ids']>=0);who=z['ids'][u,b];pos=z['poses'][u]
    ang=pos[:,2]+l.policy.ANG[b]
    rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
    np.testing.assert_allclose(np.linalg.norm(rays-centers[u*100,who],axis=1),h[0,who,4],atol=5e-6,rtol=0)
    assert set(who.tolist())<={0,1,2} and row['seen']==len(set(who.tolist()))
    q=Actor(L,arm,None,c,cal)
    for k,x in enumerate(z['states']):
        guard()
        assert np.array_equal(q.command(k,x,None,None),z['actions'][k])
    assert all(row[k]==v for k,v in metrics(ep,c,row).items())
    return n,q,z,a
def independently(c,a):
    n=len(a);ts=np.arange(1,n+1)/500
    for j,path in enumerate(c['paths']):
        timepoints=np.array([0.]+[s[0] for s in path])
        for m in range(2):
            points=c['org'][j][m]+np.r_[0.,np.cumsum(np.diff(timepoints)*np.array([v[1+m] for v in path]))]
            np.testing.assert_allclose(a[:,7+2*j+m],np.interp(ts,timepoints,points),atol=1e-12,rtol=0)
    k=np.arange(n);xy=a[:,:2];low=np.flatnonzero((k>=500)&(np.hypot(*(xy-xy[np.maximum(k-500,0)]).T)<.025))
    accum=np.zeros(n+1,int);np.add.at(accum,low,1);np.add.at(accum,np.minimum(n,low+1001),-1)
    hazard=np.zeros(n-1,bool)
    for j in range(3):
        pos=a[:,7+2*j:9+2*j];dx,dy=(pos[1:]-xy[1:]).T;vx,vy=np.diff(pos,axis=0).T
        hazard|=(np.hypot(dx,dy)<1.5)&(dx*vx+dy*vy<0)
    return (int(((accum.cumsum()[1:n]>0)&hazard).sum())+int(a[-1,3])*(p.CAP-n))/p.CAP
def verify_role(L,d,role):
    proof=end('verify');assert proof==end('zero')
    rows=end(role)['rows'];out={}
    for j,(row,job) in enumerate(zip(rows,jobs(d,role),strict=True)):
        guard();n,q,z,a=check(L,role,j,row,job,proof,d);key,arm,cal=job
        assert independently(d['cards'][key],a)==row['exposure']
        if arm!='straight':assert np.array_equal(z['actions'][0],proof[key]['action'])
        else:
            idx=np.arange(len(z['actions']));assert np.array_equal(z['actions'][:,0],np.where((idx>=44)&(idx<80),-1.,1.))
            assert not z['actions'][:,1].any()
        rec={k:row[k] for k in ['outcome','steps','seconds','contacts','exposure','stopped_hit','stopped_s','recovery','seen']}
        if arm in ARMS:
            rec['multiple']=sum(len(m)>1 for m in q.q.events)
            rec['active']=sum(m is not None for m in q.q.pool)
            rec['changes']=sum(a!=b and b is not None for a,b in zip(q.q.pool,q.q.pool[1:]))
        out.setdefault(arm,{})[key]=rec
    return out
def audit(work,d,screen):
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        probe=verify_role(L,d,'probe')
        feasible=[k for k,v in probe['straight'].items() if v['outcome']=='arrival' or probe['prior'][k]['outcome']=='arrival']
        valid=len(feasible)>=4 and len(set(k[1] for k in feasible))==2
        if screen:return dict(state='AUDIT_PASS',feasible=feasible,eligible=valid,probe=probe)
        assert valid and probe==end('screen')['probe']
        training={}
        for role in ['round1','round2']:
            training[role]=verify_role(L,d,role)
            u=update(end(role)['rows'],role,True)
            for arm in ARMS:
                for k,v in u[arm].items():np.testing.assert_allclose(v,end(role)['update'][arm][k],rtol=0,atol=1e-12)
        test=verify_role(L,d,'test')
    rows=sum([end(k)['rows'] for k in ['probe','round1','round2','test']],[])
    total=sum(r['steps'] for r in rows);assert len(rows)==144 and total<=d['maximum']
    counts={}
    for arm,table in test.items():
        counts[arm]={k:sum(v['outcome']==k for v in table.values()) for k in ['arrival','collision','timeout','boundary']}
        counts[arm].update(stopped=sum(v['stopped_hit'] for v in table.values()),retained=sum(v['outcome']==test['prior'][key]['outcome']=='arrival' for key,v in table.items()))
    b=counts['prior'];now=counts['safeNN']
    ok=now['arrival']>b['arrival'] and now['retained']==b['arrival'] and now['collision']<b['collision'] and now['timeout']<=b['timeout'] and now['stopped']<=b['stopped'] and not now['boundary']
    return dict(state='AUDIT_PASS',physics=total,missing=0,training=training,test=test,counts=counts,eligible=ok,cold_steps=0)
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role=='close' and not end('screen')['eligible']:end('screen')
    elif role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<2**30
        t.receipt([HERE,AUTH,PROTO,Path(pool.__file__),*sorted(v for v in OUT.rglob('*') if v.is_file())],OUT/'LOCAL_READBACK.json')
        return
    if role not in ['zero','verify','probe','screen']:assert end('screen')['eligible']
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return w.native(work,d,role)
        if role in ('screen','audit'):return audit(work,d,role=='screen')
        rows=w.gather(work,d,role)
        return dict(rows=rows,update=update(rows,role) if role.startswith('round') else {})
    result=l.record(work,execute)
    print(role,'PASS',result.get('counts',result.get('eligible',len(result))),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),w.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])

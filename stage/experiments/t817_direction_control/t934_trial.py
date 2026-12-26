"""Action-conditioned risk learning on independent Stage scenes."""
import t931_refresh as oldrun
from t931_refresh import *
import t934_workers as smt
import t934_value as value
HERE=Path(__file__).resolve()
OUT=pilot.OUT=w.OUT=oldrun.OUT=fixed.RUNS/'t934_trial'
AUTH=pilot.AUTH=w.AUTH=oldrun.AUTH=base.DOC/'T934_TRIAL_AUTHORIZATION.json'
PROTO=base.DOC/'T934_TRIAL_PROTOCOL.md'
ROLES=['prepare','zero','verify','train','fit','test','audit','close']
def cards():
    result={}
    for g,(ox,oy,dist,shift) in enumerate([(-3.057,-2.672,2.89,0.),(-2.093,2.731,2.96,.09),(-2.506,-.198,2.92,.045)]):
        for i,s in enumerate([1.,-1.]):
            for m,name in enumerate(['front','rear','pause','turn']):
                x=ox-.12*i-.017*m;y=oy+.19*i+.042*m
                front=[1.40,2.17,1.58,1.79][m]+shift
                rear=[-.61,-.13,-.48,-.32][m]
                tau=[9.8,12.1,11.6,12.9][m]+shift*3
                org=[[x+front,y+s*1.97],[x-.64,y-s*2.12],[x+3.26,y+s*3.19]]
                paths=[[[tau,0.,-s*1.97/tau],[30.,0.,-s*.17]],
                       [[12.,(rear+.64)/12,s*2.12/12],[23.,.035,s*.16]],
                       [[6.,-.02,-s*.12],[17.,0.,-s*.17],[33.,.025,-s*.13]]]
                if name=='pause':paths[0]=[[4.,0.,-s*.18],[6.,0.,0.],[tau,0.,-s*1.25/(tau-6)],[30.,0.,-s*.16]]
                if name=='turn':paths[0]=[[5.,.025,-s*.14],[tau,-.052,-s*1.27/(tau-5)],[28.,-.02,-s*.19]]
                result[f'{g}{i}{name}']=dict(pose=[x,y,0.],goal=[x+dist,y],limit=p.CAP,org=org,paths=paths,radii=[.272,.252,.245])
    return result
def register():
    assert not OUT.exists() and not AUTH.exists()
    for n in ['t931_refresh','t932_panel','t933_crowd']:t.check_receipt(fixed.RUNS/n/'LOCAL_READBACK.json')
    prior=base.DOC/'T931_REFRESH_AUTHORIZATION.json'
    d=l.y.provenance(cards(),[l.y.AUTH,l.AUTH]+[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in ['920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO','928_TRIAL','931_REFRESH']])
    d['inputs'].update(read(prior)['inputs'])
    for path in [HERE,PROTO,Path(smt.__file__),Path(oldrun.__file__),Path(value.__file__),Path(value.prior.__file__),fixed.RUNS/'t931_refresh/round2/RESULT.json',fixed.RUNS/'t931_refresh/LOCAL_READBACK.json']:
        d['inputs'][base.pin(path)]=fixed.sha(path)
    for c in d['cards'].values():tracks(c)
    d.update(roles=ROLES,maximum=104*p.CAP,theta=read(prior)['theta'],cpus=smt.topology())
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered',d['min_gap'])
class Actor(old.Actor):
    def __init__(self,L,arm,model,c,cal):
        if arm=='T917':super().__init__(L,arm,model,c,cal);return
        self.q=value.make(L,cal['theta'],end('fit')[arm] if arm in ['return','safety'] else None,cal['offset'])
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        base.set_stream(self.q,None)
w.Actor=oldrun.Actor=Actor
def jobs(d,role):
    if role=='train':
        return [(k,'sample',dict(theta=d['theta'],offset=v)) for v in [[0.,0.],[-1.,0.],[1.,0.],[0.,-1.],[0.,1.]] for k in sorted(d['cards']) if k[0]!='2']
    assert role=='test'
    return [(k,arm,dict(theta=d['theta'],offset=None)) for arm in ['prior','return','safety'] for k in sorted(d['cards']) if k[0]=='2']
def native(work,d,role,i=None):
    if i is None:return w.native(work,d,role)
    # Original harness strides by eight. Give each SMT bank its own eight-way batch.
    bank=i//8
    local=[job for j,job in enumerate(jobs(d,role)) if (j//8)%2==bank]
    with patch.object(w,'jobs',lambda *_:local):return w.native(work,d,role,i%8)
def check(L,role,j,row,job,proof,d):
    key,arm,cal=job
    ep=OUT/role/f'slot{j%16}'/str(j//16);c=d['cards'][key]
    assert end(f'{role}/slot{j%16}')[str(j//16)]==row==read(ep/'DONE.json')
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
def verify(L,d,role):
    proof=end('verify');assert proof==end('zero')
    for j,(row,job) in enumerate(zip(end(role),jobs(d,role),strict=True)):
        guard();n,q,z,a=check(L,role,j,row,job,proof,d)
        c=d['cards'][job[0]]
        assert independently(c,a)==row['exposure']
        assert np.array_equal(z['actions'][0],proof[job[0]]['action'])
        yield row,q.q,z,a,c
def train(L,d,cold=False):
    samples=[];changes={};rows=[];contexts={}
    for row,q,z,a,c in verify(L,d,'train'):
        key=row['key'];ctx=[x for x in q.context if x is not None]
        gap=value.labels(a,c['radii'])
        if cold:
            alt=[]
            for i,radius in enumerate(c['radii']):
                dx,dy=(a[:,7+2*i:9+2*i]-a[:,:2]).T
                phi=np.arctan2(dy,dx)-a[:,2];rad=np.hypot(dx,dy)
                alt.append((np.hypot(np.maximum(0.,rad*abs(np.cos(phi))-.55),np.maximum(0.,rad*abs(np.sin(phi))-.39))-radius).min())
            assert abs(min(alt)-gap)<1e-11
        bad=int(row['outcome'] in ('collision','boundary'))
        reward=float(row['outcome']=='arrival')-.1*len(a)/p.CAP
        cost=bad+.35*float(np.clip((.22-gap)/.22,0.,1.))+.35*row['exposure']
        changes.setdefault(key,[]).append(row['outcome'])
        if ctx:
            assert contexts.setdefault(key,ctx[0])==ctx[0]
            for i,x in enumerate(ctx):
                samples.append((x,row['cal']['offset'],[reward,cost],.5/len(ctx)+.5*int(i==0)))
        rows.append(dict(key=key,offset=row['cal']['offset'],gap=gap,cost=cost,active=len(ctx),outcome=row['outcome']))
    assert len(rows)==80
    return dict(**value.fit(L.torch,samples,guard),pairs=sum(len(set(v))>1 for v in changes.values()),train=rows)
def audit(work,d,role):
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        if role=='fit':return train(L,d)
        fit=end('fit');assert train(L,d,True)==fit
        rows={};total=sum(v['steps'] for v in end('train'))
        for row,q,z,a,c in verify(L,d,'test'):
            total+=len(a);arm=row['arm'];k=row['key']
            rows.setdefault(arm,{})[k]=dict(outcome=row['outcome'],time=row['seconds'],steps=len(a),contacts=row['contacts'],exposure=row['exposure'],stop_hit=row['stopped_hit'],gap=value.labels(a,c['radii']),active=sum(v is not None for v in q.context))
    assert total<=d['maximum'] and len(end('test'))==24
    counts={arm:{m:sum(v['outcome']==m for v in rr.values()) for m in ['arrival','collision','timeout','boundary']} for arm,rr in rows.items()}
    retained=sum(v['outcome']==rows['prior'][k]['outcome']=='arrival' for k,v in rows['safety'].items())
    ok=retained==counts['prior']['arrival'] and counts['safety']['collision']<=counts['prior']['collision'] and not counts['safety']['timeout']+counts['safety']['boundary']
    return dict(state='AUDIT_PASS',counts=counts,items=rows,physics=total,retained=retained,eligible=ok,missing=0,pairs=fit['pairs'])
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<2**30
        t.receipt([HERE,AUTH,PROTO,Path(value.__file__),Path(smt.__file__),*sorted(v for v in OUT.rglob('*') if v.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role in ('fit','audit'):return audit(work,d,role)
        slots=smt.supervise(work,d,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(len(jobs(d,role)))]
    result=l.record(work,execute)
    print(role,'PASS',result.get('counts',result.get('pairs',len(result))) if isinstance(result,dict) else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])

"""Two independent crossing pedestrians, matched closing/receding pairs."""
import t919_crowd as old
import t915_pair as p
import t917_learn as l
from t917_learn import pilot,base,core,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback,guard,end
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t921_delay'
AUTH=base.DOC/'T921_DELAY_AUTHORIZATION.json'
PROTO=base.DOC/'T921_DELAY_PROTOCOL.md'
ROLES=['prepare','zero','verify','measure','audit','close']
pilot.OUT=OUT;pilot.AUTH=AUTH;p.guard=guard;p.CAP=22000
def group(prefix,x,y0,dist,front,tf,rear,tr,radius):
    out={}
    for i,sign in enumerate([1,-1]):
        a=x-.26*i;b=y0+.37*i
        for way,w in [('in',1),('out',-1)]:
            org=[[a+front,b+sign*tf*.18],[a-.70,b-sign*tr*.16]]
            vel=[[0.,-sign*.18],[w*(rear+.70)/tr,w*sign*.16]]
            out[prefix+str(i)+way]=dict(pose=[a,b,0.],goal=[a+dist,b],limit=p.CAP,org=org,vel=vel,radii=[radius,radius+.025])
    return out
def cards():return group('d',-2.948,-1.627,2.22,1.72,13.5,-.32,10.5,.265)
def tracks(c):
    h=np.zeros((1,5,5));h[0,:2,:2]=c['org'];h[0,:2,4]=c['radii']
    h[0,2:,:2]=[[36.,36.],[39.,36.],[42.,36.]];h[0,2:,4]=.25
    a=np.tile(h[:,:,:2],(p.CAP+1,1,1))
    a[:,:2]+=np.clip(np.arange(p.CAP+1)[:,None,None]*.002-np.array([0.,2.])[None,:,None],0.,22.)*np.asarray(c['vel'])
    assert np.linalg.norm(a[:,0]-a[:,1],axis=1).min()>sum(c['radii'])
    return h,a
def register():
    assert not OUT.exists() and not AUTH.exists()
    t.check_receipt(old.OUT/'LOCAL_READBACK.json')
    prev=fixed.RUNS/'t920_pair'
    t.check_receipt(prev/'LOCAL_READBACK.json')
    assert not read(prev/'audit/RESULT.json')['eligible']
    d=l.y.provenance(cards(),[l.y.AUTH,l.AUTH,base.DOC/'T920_PAIR_AUTHORIZATION.json'])
    d['inputs'][base.pin(prev/'LOCAL_READBACK.json')]=fixed.sha(prev/'LOCAL_READBACK.json')
    for f in [HERE,PROTO,p.HERE,l.HERE,old.HERE,Path(l.policy.__file__),old.OUT/'LOCAL_READBACK.json',l.OUT/'audit/RESULT.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,maximum=8*p.CAP,theta=read(l.OUT/'audit/RESULT.json')['theta'])
    for c in d['cards'].values():tracks(c)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered',d['min_gap'])
class Actor(old.Actor):
    def command(self,k,x,pose,centers):
        if self.openloop:return np.array([-1. if 38<=k<73 else .82,0.],dtype='f4')
        return super().command(k,x,None,None)
    def __init__(self,L,arm,model,c,cal):
        self.openloop=arm=='probe'
        super().__init__(L,arm,model,c,cal)
def jobs(d,role):
    return [(k,a,dict(theta=d['theta'])) for k in sorted(d['cards']) for a in ('T917','probe')]
def native(work,d,role,i=None):
    probe=role in ('zero','verify');result={}
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(p,'Actor',Actor))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        todo=[(k,'T917',dict(theta=2.)) for k in sorted(d['cards'])] if probe else jobs(d,role)[i::8]
        for index,(key,arm,cal) in enumerate(todo):
            guard();c=d['cards'][key];h,centers=tracks(c)
            ep=work/str(index);ep.mkdir()
            write(ep/'ATTEMPT.json',dict(key=key,arm=arm,cal=cal,cap=0 if probe else p.CAP))
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                s,v=p.sc.opened(d,key,N.worker,guard,ep)
            try:
                if not probe:assert v==end('verify')[key]['reset']
                row=p.episode(ep,s,arm,L,None,cal,c,h,centers,probe,mj)
                if probe:
                    assert row['seen']==2
                    result[key]=dict(reset=v,**row)
                else:
                    row.update(key=key,cal=cal,**metrics(ep,c,row))
                    write(ep/'DONE.json',row);result[str(index)]=row
            finally:s.close()
        if role=='verify':assert result==end('zero')
        return result
def metrics(ep,c,row):
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
    gap=np.linalg.norm(a[:,9:11]-a[:,:2],axis=1)
    disp=float(np.linalg.norm(a[-1,:2]-a[-501,:2]))
    return dict(rear_min=float(gap.min()),tail_m=disp,stopped_hit=bool(p.NAMES[1] in row['contacts'] and disp<.025))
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
    assert bool(a[-1,3])==bool(row['contacts']) and set(row['contacts'])<=set(p.NAMES[:2])
    assert np.array_equal(z['last'],a[-1,:3]) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
    assert len(z['actions'])==len(z['poses'])==len(z['states'])==row['decisions']==(n+99)//100
    v=proof[key]['reset']
    assert fixed.reset_values(z['states'][0],z['initial'],v['scene_sha256'],z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
    assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
    assert row['outcome']==next(v for v,m in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,m])
    h,centers=tracks(c)
    assert np.array_equal(centers[1:n+1].reshape(n,10),a[:,7:])
    for m in range(4):
        np.testing.assert_allclose(a[:,7+m],c['org'][m//2][m%2]+np.clip(np.arange(1,n+1)/500-2*(m//2),0,22)*c['vel'][m//2][m%2],atol=1e-12,rtol=0)
    u,b=np.nonzero(z['ids']>=0);who=z['ids'][u,b];pos=z['poses'][u]
    ang=pos[:,2]+l.policy.ANG[b]
    rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
    np.testing.assert_allclose(np.linalg.norm(rays-centers[u*100,who],axis=1),h[0,who,4],atol=5e-6,rtol=0)
    assert set(who.tolist())=={0,1} and row['seen']==2
    q=Actor(L,arm,None,c,cal)
    for k,x in enumerate(z['states']):
        guard()
        assert np.array_equal(q.command(k,x,None,None),z['actions'][k])
    assert all(row[k]==v for k,v in metrics(ep,c,row).items())
    return n,q,z,a
def gather(work,d,role):
    slots=l.supervise(work,d,role,HERE)
    return [slots[j%8][str(j//8)] for j in range(len(jobs(d,role)))]
def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    rows=end('measure');total=0
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for j,(row,job) in enumerate(zip(rows,jobs(d,'measure'),strict=True)):
            n,q,z,a=check(L,'measure',j,row,job,proof,d);total+=n
            assert row['stopped_hit']==bool(p.NAMES[1] in row['contacts'] and math.dist(a[-501,:2],a[-1,:2])<.025)
    for i in [0,1,4,5]:
        with np.load(OUT/'measure'/f'slot{i}/0/trace.npz') as a,np.load(OUT/'measure'/f'slot{i+2}/0/trace.npz') as b:
            for name in ('states','actions'):assert np.array_equal(a[name][:10],b[name][:10])
    assert total<=d['maximum']
    ok=any(r['stopped_hit'] for r in rows[::2]) and all(r['outcome']=='arrival' for r in rows[1::2] if r['key'].endswith('in')) and all(r['outcome']!='boundary' for r in rows)
    return dict(state='AUDIT_PASS',physics=total,missing=0,cold_steps=0,eligible=ok,items=[[r[k] for k in ['key','arm','outcome','seconds','tail_m','contacts']] for r in rows])
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([HERE,AUTH,PROTO,*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='audit':return audit(work,d)
        return gather(work,d,role)
    result=l.record(work,execute)
    print(role,'PASS',result if role=='audit' else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

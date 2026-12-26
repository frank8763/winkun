"""Two independent crossing pedestrians, matched closing/receding pairs."""
import t919_crowd as old
import t922_memory as mem
import t915_pair as p
import t917_learn as l
from t917_learn import pilot,base,core,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback,guard,end
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t927_trio'
AUTH=base.DOC/'T927_TRIO_AUTHORIZATION.json'
PROTO=base.DOC/'T927_TRIO_PROTOCOL.md'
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
def cards():
    result={}
    for prefix,x,y,dist,front,tf,rear,tr,radius,third,speed in [
        ('m',-2.627,2.52,2.78,1.94,11.9,-.19,12.0,.265,2.26,.155),
        ('n',-3.395,-1.33,2.94,2.04,12.4,-.17,12.25,.255,2.43,.17)]:
        for k,c in group(prefix,x,y,dist,front,tf,rear,tr,radius).items():
            if not k.endswith('in'):continue
            sign=1 if k[1]=='0' else -1
            for mode,w in [('cross',1),('away',-1)]:
                row=dict(c)
                row['org']=c['org']+[[c['pose'][0]+third,c['pose'][1]+sign*3.6]]
                row['vel']=c['vel']+[[0.,-sign*w*speed]]
                row['radii']=c['radii']+[.25]
                result[k[:2]+mode]=row
    return result
def tracks(c):
    h=np.zeros((1,5,5));h[0,:3,:2]=c['org'];h[0,:3,4]=c['radii']
    h[0,3:,:2]=[[39.,36.],[42.,36.]];h[0,3:,4]=.25
    a=np.tile(h[:,:,:2],(p.CAP+1,1,1))
    a[:,:3]+=np.minimum(np.arange(p.CAP+1)[:,None,None]*.002,np.array([34.,22.,34.])[None,:,None])*np.asarray(c['vel'])
    for i,j in [(0,1),(0,2),(1,2)]:assert np.linalg.norm(a[:,i]-a[:,j],axis=1).min()>sum(h[0,[i,j],4])
    return h,a
def register():
    assert not OUT.exists() and not AUTH.exists()
    train=fixed.RUNS/'t924_joint'
    for folder in [train,fixed.RUNS/'t925_panel',fixed.RUNS/'t926_crowd']:t.check_receipt(folder/'LOCAL_READBACK.json')
    a=read(train/'audit/RESULT.json')
    assert a['eligible'] and a['state']=='AUDIT_PASS'
    d=l.y.provenance(cards(),[l.y.AUTH,l.AUTH]+[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in ['920_PAIR','921_DELAY','923_WINDOW','924_JOINT']])
    for f in [HERE,PROTO,p.HERE,l.HERE,old.HERE,Path(l.policy.__file__),Path(mem.__file__),train/'LOCAL_READBACK.json',train/'audit/RESULT.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,maximum=24*p.CAP,coeff={k:a['updates']['round2'][k]['coeff'] for k in 'BD'})
    for c in d['cards'].values():tracks(c)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered',d['min_gap'])
class Actor(old.Actor):
    def __init__(self,L,arm,model,c,cal):
        if arm=='T917':super().__init__(L,arm,model,c,cal);return
        self.q=mem.make(L,cal['coeff']);self.L=L;self.hidden=None
        base.set_stream(self.q,None);self.ctrl=None;self.sat=[0,0];self.spin=0
def jobs(d,role):
    return [(k,a,dict(theta=2.) if a=='T917' else dict(coeff=d['coeff'][a])) for a in ['T917','B','D'] for k in sorted(d['cards'])]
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
                    assert 2<=row['seen']<=3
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
    return dict(rear_min=float(gap.min()),tail_m=disp,stopped_hit=bool(row['contacts'] and disp<.025))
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
    for m in range(6):
        np.testing.assert_allclose(a[:,7+m],c['org'][m//2][m%2]+np.minimum(np.arange(1,n+1)/500,22 if 2<=m<4 else 34)*c['vel'][m//2][m%2],atol=1e-12,rtol=0)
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
def gather(work,d,role):
    slots=l.supervise(work,d,role,HERE)
    return [slots[j%8][str(j//8)] for j in range(len(jobs(d,role)))]
def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    rows=end('measure');total=0;items={}
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for j,(row,job) in enumerate(zip(rows,jobs(d,'measure'),strict=True)):
            n,q,z,a=check(L,'measure',j,row,job,proof,d);total+=n
            assert row['stopped_hit']==bool(row['contacts'] and math.dist(a[-501,:2],a[-1,:2])<.025)
            assert np.array_equal(z['actions'][0],proof[row['key']]['action'])
            items.setdefault(row['arm'],{})[row['key']]=dict(outcome=row['outcome'],time=row['seconds'],contacts=row['contacts'],stopped=row['stopped_hit'],seen3=int((z['ids']==2).any(1).sum()),steps=n)
    assert total<=d['maximum'] and len(rows)==24
    return dict(state='AUDIT_PASS',physics=total,missing=0,cold_steps=0,updates=0,items=items,arrivals={a:sum(v['outcome']=='arrival' for v in table.values()) for a,table in items.items()})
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
    print(role,'PASS',result['arrivals'] if role=='audit' else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

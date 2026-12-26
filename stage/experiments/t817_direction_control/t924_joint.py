"""Factorial on-policy paired perturbations. Only D may advance."""
import t923_window as w
from t923_window import *
import t922_memory as mem
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t924_joint'
AUTH=base.DOC/'T924_JOINT_AUTHORIZATION.json'
PROTO=base.DOC/'T924_JOINT_PROTOCOL.md'
ROLES=['prepare','zero','verify','round1','round2','test','audit','close']
pilot.OUT=w.OUT=OUT;pilot.AUTH=w.AUTH=AUTH;w.HERE=HERE
arms='ABCD'
scale=np.array([2.50,.22])
def cards():
    return {**group('a',-2.826,1.175,2.29,1.96,11.6,-.20,11.8,.26),
            **group('b',-3.102,-2.205,2.32,1.93,12.0,-.18,12.2,.265),
            **group('c',-1.477,1.365,2.38,1.95,11.7,-.185,11.9,.265),
            **group('e',-2.318,-1.779,2.31,1.98,12.1,-.195,12.3,.27)}
def register():
    assert not OUT.exists() and not AUTH.exists()
    prev=fixed.RUNS/'t923_window'
    t.check_receipt(prev/'LOCAL_READBACK.json')
    assert read(prev/'audit/RESULT.json')['eligible']
    d=l.y.provenance(cards(),[l.y.AUTH,l.AUTH]+[base.DOC/('T'+s+'_AUTHORIZATION.json') for s in ['920_PAIR','921_DELAY','923_WINDOW']])
    for f in [HERE,PROTO,p.HERE,l.HERE,old.HERE,Path(l.policy.__file__),Path(mem.__file__),Path(w.__file__),prev/'LOCAL_READBACK.json',prev/'audit/RESULT.json',fixed.RUNS/'t922_terminal_cost/LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    for c in d['cards'].values():tracks(c)
    d.update(roles=ROLES,maximum=168*p.CAP,scale=scale.tolist(),arms=arms)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered',d['min_gap'])
class Actor(old.Actor):
    def __init__(self,L,arm,model,c,cal):
        if arm=='T917':super().__init__(L,arm,model,c,cal);return
        self.q=mem.make(L,cal['coeff'],arm in 'BD');self.L=L;self.hidden=None
        base.set_stream(self.q,None);self.ctrl=None;self.sat=[0,0];self.spin=0
w.Actor=Actor
def prior(role):
    if role=='round1':return {a:dict(x=[0.,0.],dual=[1.,float(a in 'CD')]) for a in arms}
    return end('round1' if role=='round2' else 'round2')['update']
def jobs(d,role):
    par=prior(role);out=[]
    if role=='test':
        for a in ['T917',*arms]:
            for k in sorted(d['cards']):
                if k[0] in 'ce':out.append((k,a,dict(theta=2.) if a=='T917' else dict(coeff=(scale*par[a]['x']).tolist())))
    else:
        eps=1. if role=='round1' else .24
        for a in arms:
            for side in '01':
                for direction in [np.array([1.,1.]),np.array([1.,-1.])]:
                    for sign in [-1,1]:
                        v=scale*(np.array(par[a]['x'])+sign*eps*direction)
                        for suffix in ['out','in']:
                            out.append((('a' if role=='round1' else 'b')+side+suffix,a,dict(coeff=v.tolist())))
    return out
w.jobs=jobs
oldmetrics=w.metrics
def metrics(ep,c,row):
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
    cost=mem.exposure(a[:,:2],a[:,9:11])+int(bool(a[-1,3]))*(22000-len(a))/22000
    return dict(**oldmetrics(ep,c,row),exposure=min(1.,cost))
w.metrics=metrics
def update(rows,role,cold=False):
    before=prior(role);result={}
    eps,lr=(1.,1.35) if role=='round1' else (.24,.20)
    for a in arms:
        data=[]
        for r in rows:
            if r['arm']!=a:continue
            bad=int(r['outcome'] in ('collision','boundary'))
            J=(1. if r['outcome']=='arrival' else (-1. if bad else -.5))-.1*r['steps']/22000
            data.append([J,bad,r['exposure'] if a in 'CD' else 0.])
        batch=np.array(data).reshape(2,2,2,2,3)
        grads=[];duals=[]
        for z in batch:
            if not cold:g,lam=mem.paired_gradient(z,before[a]['dual'],eps)
            else:
                values=z.reshape(4,2,3)
                costs=[[(u[1]+v[1])/2,max(0.,v[2]-u[2])] for u,v in values]
                lam=np.array([max(0.,before[a]['dual'][i]+sum(q[i] for q in costs)/4-target) for i,target in enumerate([1/24,.05])])
                J=[(u[0]+v[0])/2-c[0]*lam[0]-c[1]*lam[1] for (u,v),c in zip(values,costs)]
                g=np.linalg.solve([[1,1],[1,-1]],np.array([J[1]-J[0],J[3]-J[2]])/(2*eps))
            grads.append(g);duals.append(lam)
        g=np.mean(grads,axis=0);x=np.clip(np.array(before[a]['x'])+lr*g,-1.,1.)
        result[a]=dict(x=x.tolist(),coeff=(scale*x).tolist(),dual=np.mean(duals,axis=0).tolist(),gradient=g.tolist())
    return result
def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    total=0;table={};updates={};detail={}
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for role in ['round1','round2','test']:
            raw=end(role);rows=raw['rows'];assert len(rows)==(40 if role=='test' else 64)
            for j,(row,job) in enumerate(zip(rows,jobs(d,role),strict=True)):
                guard();n,q,z,a=w.check(L,role,j,row,job,proof,d);total+=n
                assert np.array_equal(z['actions'][0],proof[row['key']]['action'])
                idx=np.arange(n);past=np.maximum(0,idx-500)
                slow=np.flatnonzero((idx>=500)&(np.hypot(*(a[:,:2]-a[past,:2]).T)<.025))
                low=np.zeros(n+1,int)
                np.add.at(low,slow,1);np.add.at(low,np.minimum(n,slow+1001),-1)
                gap=a[:,9:11]-a[:,:2];delta=a[1:,9:11]-a[:-1,9:11]
                mask=(low.cumsum()[1:n]>0)&(np.hypot(*gap[1:].T)<1.5)&((delta*gap[1:]).sum(1)<0)
                assert abs((mask.sum()+(22000-n)*a[-1,3])/22000-row['exposure'])<1e-12
                if role=='test':
                    feat=np.asarray(q.q.features) if row['arm']!='T917' else np.zeros((1,3))
                    detail[row['arm']+row['key']]=dict(outcome=row['outcome'],seconds=row['seconds'],contacts=row['contacts'],active=int((feat[:,0]>0).sum()),remembered=int(((feat[:,0]>0)&(feat[:,2]>0)).sum()),stopped_hit=row['stopped_hit'])
            table[role]={a:[r['outcome'] for r in rows if r['arm']==a] for a in ['T917',*arms]}
            if role!='test':
                u=update(rows,role,True)
                for a in arms:
                    for k in u[a]:np.testing.assert_allclose(u[a][k],raw['update'][a][k],rtol=0,atol=1e-12)
                updates[role]=raw['update']
    assert total<=d['maximum']
    b=table['test']['T917'];c=table['test']['D'];theta=updates['round2']['D']['coeff']
    ok=all(abs(v)>1e-8 for v in theta) and c.count('arrival')>b.count('arrival') and c.count('collision')<b.count('collision') and c.count('timeout')<=b.count('timeout') and all(x!='arrival' or y=='arrival' for x,y in zip(b,c)) and not any('boundary' in v for part in table.values() for v in part.values())
    return dict(state='AUDIT_PASS',physics=total,cold_steps=0,missing=0,updates=updates,theta=theta,eligible=ok,test=table['test'],detail=detail)
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<2**30
        t.receipt([HERE,AUTH,PROTO,Path(mem.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return w.native(work,d,role)
        if role=='audit':return audit(work,d)
        rows=w.gather(work,d,role)
        return dict(rows=rows,update=update(rows,role) if role!='test' else {})
    result=l.record(work,execute)
    print(role,'PASS',result.get('update',result.get('test',len(result))),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),w.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

"""Three independent training roles, then a matched held-out comparison."""
import t927_trio as w
from t927_trio import *
import t928_forecast as f
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t928_trial'
AUTH=base.DOC/'T928_TRIAL_AUTHORIZATION.json'
PROTO=base.DOC/'T928_TRIAL_PROTOCOL.md'
ROLES=['prepare','zero','verify','collect','fit','round1','learn1','round2','learn2','test','audit','close']
pilot.OUT=w.OUT=OUT;pilot.AUTH=w.AUTH=AUTH;w.HERE=HERE
ARMS=['NOW','CV','NN']
def cards():
    result={}
    for g,(a,b,dist,speed,early,late) in enumerate([
        (-2.841,.81,2.82,.162,8.9,17.4),(-2.123,-1.26,2.91,.175,9.3,17.1),
        (-3.273,1.28,2.75,.152,8.8,18.2),(-1.836,-.43,2.87,.168,9.1,17.8)]):
        for i,s in enumerate([1,-1]):
            for j,kind in enumerate(['near','far','leave','slant']):
                x=a-.153*i-.035*j;y=b+.34*i+.044*j
                near=kind in ['near','slant']
                dx=-.024 if kind=='slant' else 0.
                first=(.49+.021*g if near else 1.49+.025*g)
                tm=late if near else early
                org=[[x+first-dx*tm,y+s*speed*tm],[x+2.36,y-s*1.63],[x+3.37,y+s*1.19]]
                vel=[[dx,(-1 if kind!='leave' else 1)*s*speed],[0.,s*.18],[0.,s*.105]]
                result[str(g)+str(i)+kind]=dict(pose=[x,y,0.],goal=[x+dist,y],limit=p.CAP,org=org,vel=vel,radii=[.265,.255,.25])
    return result
def register():
    assert not OUT.exists() and not AUTH.exists()
    train=fixed.RUNS/'t924_joint'
    for n in ['t924_joint','t925_panel','t926_crowd','t927_trio']:t.check_receipt(fixed.RUNS/n/'LOCAL_READBACK.json')
    d=l.y.provenance(cards(),[l.y.AUTH,l.AUTH]+[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in ['920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO']])
    for path in [HERE,PROTO,p.HERE,l.HERE,old.HERE,Path(w.__file__),Path(f.__file__),Path(l.policy.__file__),Path(mem.__file__),train/'LOCAL_READBACK.json',train/'audit/RESULT.json']:
        d['inputs'][base.pin(path)]=fixed.sha(path)
    for c in d['cards'].values():tracks(c)
    d.update(roles=ROLES,maximum=136*p.CAP,theta=read(train/'audit/RESULT.json')['theta'],arms=ARMS)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered',d['min_gap'])
def params(T,arm,idx):
    if idx==0:return dict(actor=f.dump(f.network(T,'act')),dual=1.)
    return end('learn'+str(idx))[arm]
class Actor(old.Actor):
    def __init__(self,L,arm,model,c,cal):
        if arm=='T917':super().__init__(L,arm,model,c,cal);return
        cfg=dict(cal)
        if arm!='D':
            cfg.update(actor=params(L.torch,arm,cal['idx'])['actor'])
            if arm=='NN':cfg['forecast']=end('fit')['weights']
        self.q=f.make(L,cfg,arm);self.L=L;self.hidden=None
        base.set_stream(self.q,None);self.ctrl=None;self.sat=[0,0];self.spin=0
        Actor.last=self.q
w.Actor=Actor
original=w.metrics
def metrics(ep,c,row):
    return dict(**original(ep,c,row),choice=Actor.last.choice)
w.metrics=metrics
def jobs(d,role):
    out=[];g=['collect','round1','round2','test'].index(role)
    keys=sorted(k for k in d['cards'] if k[0]==str(g))
    rng=np.random.default_rng(9280+g)
    draws=rng.normal(size=(8,2))*(1.25 if g==1 else .65)
    for arm in (['D'] if not g else (['D',*ARMS] if g==3 else ARMS)):
        for j,key in enumerate(keys):
            for sign in ([0] if g in [0,3] else [-1,1]):
                out.append((key,arm,dict(theta=d['theta'],idx=max(0,g-1),noise=(sign*draws[j]).tolist())))
    return out
w.jobs=jobs
def learn(T,idx,rows):
    result={}
    for arm in ARMS:
        p0=params(T,arm,idx-1)
        result[arm]=f.optimize(T,p0['actor'],[r for r in rows if r['arm']==arm],p0['dual'],1.25 if idx==1 else .65,.86 if idx==1 else .44)
    return result
def verified(L,d,role):
    proof=end('verify');assert proof==end('zero')
    for j,(row,job) in enumerate(zip(end(role),jobs(d,role),strict=True)):
        guard();n,q,z,a=w.check(L,role,j,row,job,proof,d)
        assert np.array_equal(z['actions'][0],proof[row['key']]['action'])
        assert row['choice']==q.q.choice
        yield row,q.q,z,a
def train(L,d):
    examples=[pair for row,q,z,a in verified(L,d,'collect') for pair in f.examples(q,z,a)]
    X,Y=zip(*examples)
    return f.fit(L.torch,X,Y,guard)
def audit(work,d):
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit';T=L.torch
        fit=end('fit');assert train(L,d)==fit
        model=f.network(T,'pred',fit['weights'])
        total=sum(r['steps'] for r in end('collect'));items={};stats={};examples=[]
        for role in ['round1','round2','test']:
            for row,q,z,a in verified(L,d,role):
                total+=len(a);arm=row['arm']
                if role=='test':
                    if arm=='D':examples.extend(f.examples(q,z,a))
                    items.setdefault(arm,{})[row['key']]=dict(outcome=row['outcome'],seconds=row['seconds'],contacts=row['contacts'],stopped=row['stopped_hit'],steps=len(a),shift=q.shift.tolist(),seen=row['seen'])
            if role!='test':
                idx=int(role[-1]);u=learn(T,idx,end(role));assert end('learn'+str(idx))==u
                stats[role]={k:{t:v for t,v in val.items() if t!='actor'} for k,val in u.items()}
        X,Y=map(np.array,zip(*examples))
        pred=model(T.from_numpy(X)).detach().numpy().reshape(-1,3,2)
        err={k:np.linalg.norm(Y.reshape(-1,3,2)-v,axis=2).mean(0).tolist() for k,v in [('NOW',0.),('CV',X[:,None,:2]*.2*f.H[None,:,None]),('NN',pred)]}
        def count(arm,mode):return sum(v['outcome']==mode for v in items[arm].values())
        counts={arm:{m:count(arm,m) for m in ['arrival','collision','timeout','boundary']} for arm in items}
        gain=all(count('NN','arrival')>count(k,'arrival') and count('NN','collision')<count(k,'collision') and count('NN','timeout')<=count(k,'timeout') and all(v['outcome']!='arrival' or items['NN'][key]['outcome']=='arrival' for key,v in items[k].items()) for k in ['D','NOW'])
        assert total<=d['maximum'] and len(end('collect'))==8 and all(len(end(r))==48 for r in ('round1','round2')) and len(end('test'))==32
        ok=gain and not count('NN','boundary') and sum(err['NN'])<sum(err['NOW'])
        return dict(state='AUDIT_PASS',physics=total,missing=0,cold_steps=0,updates=stats,counts=counts,items=items,forecast_mae_m=err,tracks=len(X),train_tracks=fit['n'],eligible=ok)
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<2**30
        t.receipt([HERE,AUTH,PROTO,Path(f.__file__),*sorted(v for v in OUT.rglob('*') if v.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return w.native(work,d,role)
        if role=='audit':return audit(work,d)
        if role=='fit':
            with ExitStack() as stack:
                L,_=l.bind(stack,work,14);sys.argv[1]='audit'
                return train(L,d)
        if role.startswith('learn'):
            import torch as T
            return learn(T,int(role[-1]),end('round'+role[-1]))
        return w.gather(work,d,role)
    result=l.record(work,execute)
    print(role,'PASS',result.get('counts',len(result)) if isinstance(result,dict) else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),w.native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

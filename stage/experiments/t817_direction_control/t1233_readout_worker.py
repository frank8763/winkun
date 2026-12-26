"""T1233. One pre-registered finite acquisition or scoring process. Never trains."""
from t1178_control import *
import numpy as np, math, itertools, gzip
from unittest.mock import patch
from contextlib import ExitStack
from collections import deque
import t1097_returns as old
from t1097_returns import x,n,TERMS,net,actor,draw
O=R/'t1233_visible_boundary'/'CONTINUE'
F=R/'t1202_motion_risk/FIT.json'
M=R/'t1098_readout/risk/MODEL.json'
W=R/'t1173_strict_w'
HASH='eaef43e2cbf614a9246e33095c452ab5ef5b06af0813bfa3e29214638f4dcb92'
def weights(ind):
    a=load(old.ACT)['models']
    u,v=[a[k]['state'] for k in ('ordinary_remaining','paired_remaining')]
    assert u.keys()==v.keys()
    if ind:
        z={k:np.mean(np.stack([u[k],v[k]]),axis=0,dtype='f8').tolist() for k in u}
    else:z={k:(.5*np.array(u[k])+.5*np.array(v[k])).tolist() for k in u}
    assert net.digest(z)==HASH
    return z
class Guard:
    def __init__(self,cpu):
        self.cpu=cpu
        self.owner=load(O/'READOUT_OWNER.json')
        self.last=0
    def check(self,force=False):
        if force or time.monotonic()-self.last>.05:
            assert os.sched_getaffinity(0)=={self.cpu}
            assert self.owner['pid']==os.getppid() and self.owner['ticks']==ticks(os.getppid())
            assert time.monotonic()<self.owner['until'] and not (O/'STOP').exists() and not (O.parent/'STOP').exists()
            self.last=time.monotonic()
def design():return cards
def capture(engine,path,name,b,guard,ledger,zero,model):
    _,panel,surface,mj,plant=engine
    path.mkdir()
    c=design()[name]
    q=actor(model)
    with n.session(engine,path,name,guard) as (s,lim),ExitStack() as stack:
        e=s.env
        m=e.model
        gs=[m.geom(t).id for t in panel.NAMES]
        xy=np.array(c['origin'])+np.arange(901)[:,None,None]*.002*np.array(c['velocity'])
        place=panel.fixture(m,gs,xy)
        pairs=surface.prior.geometry_pairs(e)
        scratch=mj.MjData(m)
        assert len(pairs)==78
        inner=deque([n.raw(s,mj,gs)]*4,maxlen=4)
        assert zero['initial']==x.digest(n.frame(s,inner,lim)) and lim==zero['limits'] and s.scene==zero['scene']
        file=stack.enter_context((path/'decisions.jsonl').open('x'))
        log=stack.enter_context(gzip.open(path/'ticks.jsonl.gz','xt',compresslevel=1))
        frames=[]
        while s.steps<900:
            guard.check(True)
            k=s.steps//100
            f=n.frame(s,inner,lim)
            frames.append(f)
            a=q.step(np.array(f['packet'])).tolist()
            if not k:assert a==zero['action']
            cmd=draw(c,b,f['previous']) if k==5 and b else dict(a=a,source='frozen')
            prior=dict(frame=f,query=a,command=cmd,k=k)
            if k>=5:
                prior.update(observation_hash=x.digest([r['packet'] for r in frames[-6:]]),action_hash=x.digest(cmd['a']))
            x.line(file,prior)
            u=np.asarray(cmd['a'],dtype='f4')
            for j in range(100):
                guard.check()
                assert s.steps<900 and ledger.tell()<72900
                place(s.steps+1)
                s.obs,reward,s.term,s.trunc,s.info=s.native.step_checked(e,u)
                ledger.write(b'1')
                s.steps+=1
                step=int(e.step_count)
                assert step==s.steps and np.array_equal(e.data.geom_xpos[gs,:2],xy[step])
                rec=plant.get_last_step_record(e.data)
                assert rec['physics_calls']==1
                flags=[bool(s.info['collision']),bool(s.info['reach_goal']),bool(s.trunc),bool(max(abs(e.data.qpos[:2]))>7.5)]
                status='collision' if flags[0] else 'offroad' if flags[3] else 'arrival' if flags[1] else 'timeout' if flags[2] else 'running'
                g=surface.snapshot(mj,m,scratch,pairs,e.data.qpos,False)
                contact=sorted(panel.base.ref.contacts(e,mj)) if flags[0] else []
                gap=g[:2].tolist()
                for i,t in enumerate(panel.NAMES[:2]):
                    if t in contact:gap[i]=0.
                terms=[float(s.info['reward_'+t]) for t in TERMS]
                assert abs(sum(terms)-reward)<1e-10 and math.isfinite(reward)
                z=dict(reward=float(reward),terms=terms,step=step,time=float(e.data.time),gap=gap,status=status,contact=contact,flags=flags,
                       center=[rec['rear_mean'],rec['center_steer']],entered=rec['action_entering_dense_step'],
                       ctrl=e.data.ctrl[lim['actuator_indices']].tolist(),qpos=e.data.qpos.tolist(),surface=g.tolist())
                log.write(x.dumps(z)+'\n')
                if status!='running':break
                if step%100 in (97,98,99,0):inner.append(n.raw(s,mj,gs))
            s.previous=u
            s.pn=j+1
            if status!='running':break
        assert net.digest(net.export(q.net))==HASH

def physical(mode,root,cpu,guard):
    model=weights(mode=='AUDIT_RESET')
    with patch.object(old,'HASH',HASH),patch.object(old,'design',design),patch.object(x,'design',design):
        if mode!='COLLECT':
            with patch.object(old,'state',lambda:model),patch.object(old,'synthetic',lambda:{'separate':True}):
                old.reset_test(root,guard)
            return
        zero=load(root.parent/'AUDIT_RESET/RESULT.json')
        assert zero==load(root.parent/'MAIN_RESET/RESULT.json')
        root.mkdir()
        with old.native(root,guard,False,cpu) as engine,(root/'steps.u8').open('xb',buffering=0) as ledger:
            for k in sorted(cards)[(8,9,10,11,12,13,15).index(cpu)::7]:
                guard.check(True)
                capture(engine,root/k,k,0,guard,ledger,zero['cards'][k],model)
                with (root/k/'decisions.jsonl').open() as stream:
                    a=list(map(json.loads,itertools.islice(stream,6)))
                assert len(a)==6 and [q['k'] for q in a]==list(range(6))
                for j,row in enumerate(a):
                    f=row['frame']
                    assert f['step']==100*j and abs(f['time']-.2*j)<1e-9
                    old.cold.packet(f)
                    assert row['query']==row['command']['a']
                obs=[v['frame']['packet'] for v in a];action=a[5]['command']['a']
                ids=[x.digest(obs),x.digest(action)]
                assert ids==[a[5]['observation_hash'],a[5]['action_hash']]
                put(root.parent/'input'/(k+'.json'),[obs,action,ids])

def infer(samples,ind):
    from t1098_data import readout
    m=load(F)['data']['model'];direct=load(M)
    panel={};refs=[];samples=sorted(samples.items())
    if ind:
        from t1202_cold import measure,gap,predict
        from t1098_independent import risk
    else:
        import t1202_gpu as G
        from t1098_fit import numpy_risk
        t=G.t;t.set_num_threads(1);t.use_deterministic_algorithms(True)
    for k,(history,a,ids) in samples:
        assert [x.digest(history),x.digest(a)]==ids
        h=np.asarray(history,dtype='f8')
        assert h.shape==(6,120) and len(a)==2 and max(map(abs,a))<=1
        refs.append(dict(feature=readout(h),action_normalized=a))
        if ind:
            motion=measure(h)
            g=[1000*gap(complex(px+.6*vx-.598*h[5,53],py+.6*vy)) for px,py,vx,vy in motion]
            row=[ids,a,list(h[5,53:56])+list(h[5,113:119]),motion,g]
            panel[k]=predict(row,m) if len(motion)==2 else None
        else:
            mv=G.observe(h)
            panel[k]=[ids,a,np.r_[h[-1,53:56],h[-1,113:119]].tolist(),mv] if len(mv)==2 else None
    cloud=load(W/('INDEPENDENT.json' if ind else 'TRAIN.json'))['findings']['cloud']
    pts=[sorted({(d,s) for _,j,d,s in cloud if not only or j==5}) for only in (False,True)]
    assert list(map(len,pts))==[1731,690]
    if ind:
        base=[risk(r,direct) for r in refs]
        comp=[[b[3].tolist(),b[2].tolist()] for b in base]
        dist=[[min(math.dist(row[1][1],z) for z in s) for s in pts] for row in samples]
    else:
        with t.inference_mode():
            gpu=G.gpu;fn=G.fn
            mu0,sd0,p0,d0=numpy_risk(direct,refs)
            comp=[[d.tolist(),p.tolist()] for d,p in zip(d0,p0,strict=True)]
            actions=gpu([r['action_normalized'] for r in refs])
            dist=t.stack([t.linalg.vector_norm(actions[:,None,:]-gpu(p)[None,:,:],dim=2).amin(1) for p in pts],1).tolist()
            good={k:v for k,v in panel.items() if v is not None}
            if good:
                tr=gpu([r[3] for r in good.values()])
                X=(tr[:,:,0]+.6*tr[:,:,2]-.598*gpu([r[2][0] for r in good.values()])[:,None]).abs()
                Y=(tr[:,:,1]+.6*tr[:,:,3]).abs()
                base=t.hypot(t.relu(X-.43),t.relu(Y-.27))
                tire=t.hypot(t.relu((X-.30).abs()-.12),t.relu(Y-.305))
                for z,mm in zip(good.values(),((t.minimum(base,tire)-.22)*1000).tolist(),strict=True):z.append(mm)
                A,g,u=G.pack(list(good.values()))
                h=t.tanh(fn.linear(((A-gpu(m['mean']))/gpu(m['scale'])).clamp(-6,6),gpu(m['w']),gpu(m['b'])))
                mu,sd,l,i=G.compute(fn.linear(h,gpu(m['out']),gpu(m['bias'])),g,u)
                p=l.sigmoid();c=t.where(p>=.5,i+1,0)
                for k,mm,ss,pp,cc,ll in zip(good,mu.tolist(),sd.tolist(),p.tolist(),c.tolist(),l.tolist(),strict=True):
                    v=good[k];panel[k]=[*v[:2],mm,ss,pp,cc,ll,v[4]]
            t.cuda.synchronize()
    return {k:[panel[k],*b,d] for k,b,d in zip(panel,comp,dist,strict=True)}

def decode(seq,ind):
    assert 500<len(seq)<=900
    if ind:
        for i,r in enumerate(seq,1):
            assert r['step']==i and abs(r['time']-.002*i)<1e-9
            assert abs(math.fsum(r['terms'])-r['reward'])<1e-9
            if i<len(seq):assert not any(r['flags'])
        a=seq[500:800];last=a[-1]
        if last['flags'][0]:
            roles=[k for k in ('front','rear') if 'real_circle_obs_'+str(int(k=='rear')) in last['contact']]
            assert len(roles)==1
            label=roles[0]
        else:label='none' if len(a)==300 else 'censored'
        gap=[min(1000*r['gap'][j] for r in a) for j in (0,1)]
        clean=all(min(r['gap'])>=.05 for r in seq[:500])
        return [len(a),label,gap,clean,len(seq),seq[-1]['status'],[min(1000*r['gap'][j] for r in seq) for j in (0,1)]]
    z=old.label(seq,500,300)
    assert np.array_equal([r['step'] for r in seq],np.arange(1,len(seq)+1))
    assert np.max(np.abs(np.array([r['time'] for r in seq])-np.arange(1,len(seq)+1)/500))<1e-9
    g=np.array([r['gap'] for r in seq])*1000
    return [z['n'],z['cause'] or ('none' if z['full'] else 'censored'),g[500:800].min(0).tolist(),
            not any(z['prior_below']),len(seq),seq[-1]['status'],g.min(0).tolist()]

def analyze(root,ind,stage):
    import t1202_cold as C
    if not ind:import t1202_gpu as G
    seal=load(root/'PREDICTION_SEAL.json');verify(seal['pins'])
    preds=load(root/('COLD.json' if ind else 'GPU.json'))
    truth={};obs={};pr={};dist={}
    for k,(z,d,p,ds) in preds.items():
        path,=root.glob('COLLECT_*/'+k+'/ticks.jsonl.gz')
        with gzip.open(path,'rt') as f:
            raw=[json.loads(line) for line in f] if ind else list(map(json.loads,f))
        y=decode(raw,ind)
        truth[k]=y
        if stage=='CAL' and cards[k]['split']=='TRAIN':continue
        pr[k]=z;dist[k]=ds
        obs[k]=[y[0],y[1],y[2],d,p,y[3]]
    res=dict(truth=truth,steps=sum(z[4] for z in truth.values()),points=dist)
    if stage=='CAL':
        if ind:
            vals={}
            for k,z in pr.items():
                if truth[k][0]==300:
                    v=max((a-b)/s for a,b,s in zip(z[2],truth[k][2],z[3],strict=True))
                    f=k.split('-V')[0];vals[f]=max(v,vals.get(f,v))
            rank=math.ceil(.95*(len(vals)+1))
            q=max(0.,sorted(vals.values())[rank-1]) if len(vals)==rank==20 else None
        else:
            vals={}
            for f in sorted({k[:-3] for k in pr}):
                ix=[k for k in pr if k.startswith(f+'-') and truth[k][0]==300]
                if ix:
                    vals[f]=float(((G.gpu([pr[k][2] for k in ix])-G.gpu([truth[k][2] for k in ix]))/G.gpu([pr[k][3] for k in ix])).max())
            rank=int(np.ceil(.95*(1+len(vals))))
            q=float(np.maximum(0.,np.max(list(vals.values())))) if len(vals)==20 else None
        return dict(**res,maxima=vals,rank=rank,q=q)
    q=load(O/'Q95.json')['q']
    route=C if ind else G
    with patch.object(route,'observations',lambda *args:obs.items()):
        score=route.score('T1233',pr,q)
    pairs={}
    for j in (1,2):
        rows={}
        for f in sorted({k[:-3] for k in pr}):
            a,b=[f+'-V'+str(i) for i in (0,j)]
            if ind:
                if any(truth[k][0]!=300 for k in (a,b)):continue
                events=[['none','front','rear'].index(truth[k][1]) for k in (a,b)]
                calls=[pr[k][5] for k in (a,b)]
                rows[f]=[events,calls,pr[a][4]-pr[b][4],events==calls]
            else:
                if min(obs[a][0],obs[b][0])==300:
                    e=np.array([dict(none=0,rear=2,front=1)[obs[k][1]] for k in [a,b]])
                    c=np.array([pr[a][5],pr[b][5]])
                    rows[f]=[e.tolist(),c.tolist(),float(-np.diff([pr[a][4],pr[b][4]])[0]),bool(np.array_equal(c,e))]
        pairs[str(j)]=rows
    fam=[score['families'].get(f,[0,0]) for f in sorted({k[:-3] for k in pr})]
    idx=np.random.default_rng(1098).integers(len(fam),size=(5000,len(fam)))
    if ind:
        counts=[tuple(map(sum,zip(*(fam[i] for i in row)))) for row in idx]
        v=sorted(a/b for a,b in counts if b)
        def pct(y):
            t=y*(len(v)-1);i=int(t)
            return v[i]+(v[math.ceil(t)]-v[i])*(t-i)
        ci=[pct(.025),pct(.975)]
    else:
        counts=np.array(fam)[idx].sum(1);good=counts[:,1]>0
        ci=np.percentile(counts[good,0]/counts[good,1],[2.5,97.5]).tolist()
    return dict(**res,pairs=pairs,risk=score,coverage_ci=ci)
def fixtures(ind):
    if ind:
        from t1176_cold_continued import fixtures as test
        test()
    tests=[]
    for count in [1,99,100,299,300,301]:
        for cause in ['collision','arrival','timeout']:
            data=[dict(step=i,time=i/500,status='running',contact=[],gap=[.05,.072],flags=[False]*4,terms=[0.]*10,reward=0.) for i in range(1,501+count)]
            hit=cause=='collision'
            data[-1].update(status=cause,contact=['real_circle_obs_1'] if hit else [],flags=[hit,cause=='arrival',cause=='timeout',False])
            y=decode(data,ind)
            assert y[1]==('rear' if hit and count<=300 else 'none' if count>=300 else 'censored')
            tests.append(y)
    return dict(tests=tests,digest=net.digest(weights(ind)))
if __name__=='__main__':
    stage,mode,cs=sys.argv[1:];cpu=int(cs)
    guard=Guard(cpu);guard.check(True)
    assert sha(O.parent/'REGISTRATION.json')==os.environ['REG_SHA']
    root=O/stage
    if stage=='DEV':assert sha(O/'Q95.json')==os.environ['Q_SHA'] and load(O/'Q95.json')['q'] is not None
    cards=load(O.parent/'REGISTRATION.json')['cards'][stage] if stage in ('CAL','DEV') else {}
    name=mode+('_'+cs if mode=='COLLECT' else '')
    put(root/(name+'_ID.json'),who())
    if mode in ('AUDIT_RESET','MAIN_RESET','COLLECT'):physical(mode,root/name,cpu,guard)
    elif mode in ('COLD','GPU'):
        inputs={f.stem:load(f) for f in sorted((root/'input').glob('*.json'))}
        assert set(inputs)==set(cards)
        put(root/(name+'.json'),infer(inputs,mode=='COLD'))
    elif mode in ('AUDIT','MAIN'):
        assert sha(root/'PREDICTION_SEAL.json')==os.environ['SEAL_SHA']
        put(root/(name+'.json'),analyze(root,mode=='AUDIT',stage))
    elif stage=='SYNTH':
        put(root/(name+'.json'),fixtures(mode=='INDEP'))
    else:raise ValueError(mode)

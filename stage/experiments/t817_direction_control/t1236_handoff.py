"""One shot, TRAIN only. Never imports a simulator or an actor."""
from t1178_control import *
from t1165_compare import match
import gzip,math,struct,itertools,concurrent.futures as cf
import numpy as np
P=D/'T1236_HANDOFF_FEASIBILITY.md'
PRIOR='2a0dc9b4586f1ec037627d7c2241c52da4aa6997026dcf4600b723d89ddc5a99'
ACT='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
W=R/'t1173_strict_w/TRAIN.json'
rad=.059487946491457305
dirs={'t1124_two':'d9937f32c4e7e8a8c2bd88138cb7cbe404795c5bbc44a0d0494cb7bed91e2d10',
't1137_hold':'85c19539da164d04f07fdc4d428d18caf946dd8aa9c97b6fa3c2d4a54253293c',
't1143_triangle':'9f5e5196fef55b8b84d5636e3b8c41317eba76703a9d17278507429141230cee',
't1144_single':'a675a72761248c0864b39db130fbb435c20188f4f032a683a744597b45812f41',
't1173_strict_w':'547a0d2f0d71fccf996a34ce48b936e27779f2140ec21b3838e230b00f6b1eaf',
't1235b_step600':'8450edd160d4fb44d5ac336b43d7b0e76e15d187ee3d61872d133fa7c672b02e'}
def ledger(f):return {s[66:]:s[:64] for s in f.read_text().splitlines() if s}
def freeze():
    pins={};idx={};ids=set()
    for dr,h in dirs.items():
        d=R/dr; ack=d/'RECEIPT.sha256'
        assert sha(ack)==h
        pins[rel(ack)]=h
        book=ledger(ack);verify(book);pins.update(book)
        assert rel(d/'SHA256.txt') in book
        src=ledger(d/'SHA256.txt')
        for path,s in src.items():
            if (ROOT/path).parent==d and path.endswith(('REGISTRATION.json','TRAIN.json','RESULT.json','INDEPENDENT.json','_IDENTITY.json','START.json','CLOSEOUT.json')):
                pins[path]=s
            if '/physical/' in path and dr in ('t1124_two','t1137_hold','t1144_single','t1143_triangle'):
                assert idx.setdefault(path,s)==s
        verify(pins)
        for path in list(pins):
            if (ROOT/path).parent!=d or not path.endswith('.json'):continue
            v=load(ROOT/path)
            if not isinstance(v,dict):continue
            if v.get('ticks') and v.get('pid'):ids.add((int(v['pid']),int(v['ticks'])))
            for a in ('retired','retired_predecessors'):
                if isinstance(v.get(a),list):ids.update(tuple(x) for x in v[a] if isinstance(x,list) and len(x)==2)
    assert rel(W) in pins
    for f in [E/'t1165_compare.py',E/'t1162_control.py',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1173_STRICT_W_PROTOCOL.md',D/'T1144_SINGLE_PROTOCOL.md']:
        pins[rel(f)]=sha(f)
    z=load(R/'t1144_single/REGISTRATION.json');tri=load(R/'t1143_triangle/REGISTRATION.json')
    assert z['actor']==tri['actor']==ACT
    cards=load(R/'t1124_two/REGISTRATION.json')['cards']
    assert len(cards)==32 and all(v['split']=='TRAIN' and v['limit']==1800 for v in cards.values())
    assert len({n.split('-W')[0] for n in cards})==8
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-W')[0]).encode()).hexdigest(),16)%100<60 for n in cards)
    roots={};pairs={};nat={}
    for name,v in tri['paths'].items():
        roots[name]=str(Path(v).parent)
        if name.endswith(':N'):nat[name[:-2]]=roots[name]
    for n in sorted(cards):
        for tag in ('N6','F6','N4'):
            for j in range(5):
                key=tag+':'+n+'-B'+str(j)
                if tag!='N4' or j==4:roots[key]=str(Path(z['paths'][key]).parent)
                if tag!='N4' and j:pairs[key]=[6,tag+':'+n+'-B0',key,n+'_O',tag]
        for j in range(2):
            hit=[s for s in idx if '/t1124_two/physical/' in s and s.endswith('/'+n+'-B'+str(j)+'/decisions.jsonl')]
            assert len(hit)==1
            roots['two:'+n+str(j)]=str(Path(hit[0]).parent)
        pairs['E5:'+n]=[5,'N4:'+n+'-B4','two:'+n+'0',n+'_O','E5']
        pairs['D6:'+n]=[6,'two:'+n+'0','two:'+n+'1',n+'_O','D6']
        pairs['N5:'+n]=[5,'N6:'+n+'-B0',None,n+'_O','N5']
        assert roots[n+'_O:L']==roots['F6:'+n+'-B0']
    for c in nat:
        for sign in 'LR':
            name=c+':'+sign
            pairs[name+'H']=[6,name,name+'H',c,sign+'H']
    assert len(nat)==64 and len(pairs)==480 and len(set(roots.values()))==704
    for folder in set(roots.values()):
        for file in ('ticks.jsonl.gz','decisions.jsonl','DONE.json'):
            path=folder+'/'+file
            pins[path]=idx[path]
    return pins,ids,dict(roots=roots,pairs=pairs,natural=nat,training_authorized=False,posthoc=True)
def decision(src,cold):
    ans={};seen={}
    def take(folder,k):
        if (folder,k) not in seen:
            p=ROOT/folder/'decisions.jsonl'
            with p.open() as stream:
                rows=[json.loads(next(stream)) for _ in range(k+1)]
            assert all(r['k']==i and len(r['frame']['packet'])==120 and r['frame']['step']==i*100 for i,r in enumerate(rows))
            packs=[r['frame']['packet'] for r in rows[-6:]]
            assert len(packs)==6
            digest=hashlib.sha256(json.dumps(packs,separators=(',',':')).encode()).hexdigest()
            assert digest==rows[-1]['observation_hash']
            seen[folder,k]=(rows,digest)
        return seen[folder,k]
    for n,(k,l,r,c,group) in src['pairs'].items():
        u,h=take(src['roots'][l],k)
        a=u[k]['query'];assert a==u[k]['command']['a']
        if r:
            v,g=take(src['roots'][r],k)
            b=v[k]['command']['a']
            assert a==v[k]['query'] and h==g and a!=b
            if cold:
                assert all(p['frame']==q['frame'] and p['query']==q['query'] for p,q in zip(u,v))
                assert [p['command']['a'] for p in u[:-1]]==[p['command']['a'] for p in v[:-1]]
            else:
                assert np.array_equal([p['frame']['packet'] for p in u],[p['frame']['packet'] for p in v])
                assert np.array_equal([p['command']['a'] for p in u[:-1]],[p['command']['a'] for p in v[:-1]])
        else:b=list(struct.unpack('ff',struct.pack('ff',.76,-.90)))
        if group in ('LH','RH'):assert b[1]==a[1] and b[0]==float(np.float32(.76))
        if group=='E5':assert b==u[k-1]['command']['a']
        ans[n]=dict(k=k,a=a,b=b,h=h)
    return ans

def scalar(pts,edges,r):
    ids=list(range(len(pts)))
    def find(i):
        while ids[i]!=i:
            ids[i]=ids[ids[i]];i=ids[i]
        return i
    for i,p in enumerate(pts):
        for j in range(i):
            if math.dist(p,pts[j])<=2*r:
                u,v=find(i),find(j)
                if u!=v:ids[u]=v
    ans=[]
    for a,b in edges:
        dx,dy=b[0]-a[0],b[1]-a[1]
        A=dx*dx+dy*dy
        da,i=min((math.dist(p,a),i) for i,p in enumerate(pts))
        db,j=min((math.dist(p,b),i) for i,p in enumerate(pts))
        both=max(da,db)<=r;conn=both and find(i)==find(j)
        spans=[]
        for x,y in pts:
            ux,uy=a[0]-x,a[1]-y
            B=2*(ux*dx+uy*dy);C=ux*ux+uy*uy-r*r
            if not A:
                if C<=0:spans.append((0.,1.))
                continue
            d=B*B-4*A*C
            if d<0:continue
            l,h=max(0.,(-B-math.sqrt(d))/(2*A)),min(1.,(-B+math.sqrt(d))/(2*A))
            if l<=h:spans.append((l,h))
        t=0.
        for l,h in sorted(spans):
            if l>t:break
            t=max(h,t)
        assert t<1 or conn
        ans.append([da,db,both,conn,t==1.,t])
    return ans
def vector(pts,edges,r):
    import torch as t
    def gpu(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    c=gpu(pts);v=gpu(edges)
    dist2=lambda x:x.square().sum(-1)
    adj=dist2(c[:,None]-c[None,:])<=(2*r)**2
    # Reachability by Boolean matrix doubling. No approximate distances.
    for _ in range((len(pts)-1).bit_length()):
        w=adj.to(t.float64)
        more=(w@w)>0
        if t.equal(adj,more):break
        adj=more
    z=dist2(v[:,:,None]-c[None,None])
    d,ii=z.min(-1);d=d.sqrt()
    inside=(d<=r).all(-1)
    connected=inside & adj[ii[:,0],ii[:,1]]
    delta=v[:,1]-v[:,0];length=delta.norm(dim=-1)[:,None]
    ell=t.where(length>0,length,t.ones_like(length))
    unit=delta/ell
    q=c[None]-v[:,0,None]
    along=(unit[:,None]*q).sum(-1)
    h2=r*r-dist2(q-along[:,:,None]*unit[:,None])
    half=h2.clamp_min(0).sqrt()
    lo,hi=(along-half)/ell,(along+half)/ell
    ok=(h2>=0)&(lo<=1)&(hi>=0)
    lo=t.where(ok,lo.clamp_min(0),2.)
    hi=t.where(ok,hi.clamp_max(1),0.)
    ls,order=lo.sort(1)
    furthest=hi.gather(1,order).cummax(1).values
    prev=t.cat((t.zeros_like(ls[:,:1]),furthest[:,:-1]),1)
    reach=t.where(ls>prev,prev,1.).amin(1)
    reach=t.minimum(reach,furthest[:,-1])
    reach=t.where(length[:,0]>0,reach,inside.double())
    assert not ((reach==1)&~connected).any()
    return [[a,b,i,j,u==1.,u] for (a,b),i,j,u in zip(d.tolist(),inside.tolist(),connected.tolist(),reach.tolist())]
def geometry(src,cold):
    fn=scalar if cold else vector
    tests=[([(0.,0.),(1.,0.)],.5,True,True), ([(0.,0.),(1.,0.)],.499999,False,False),
           ([(0.,0.),(.5,.25),(1.,0.)],.29,True,False)]
    for pts,r,x,y in tests:
        z=fn(pts,[((0.,0.),(1.,0.)),((0.,0.),(0.,0.)),((2.,0.),(2.,0.))],r)
        assert z[0][3:5]==[x,y] and z[1][4] and not z[2][4],z
    d=decision(src,cold);db=load(W)['findings']
    assert len(db['cloud'])==2105 and min(.0618029965255788,rad,db['q95'])==rad
    for k,size in [(0,1731),(5,690),(6,1041)]:
        pts=sorted({(a,b) for _,s,a,b in db['cloud'] if not k or k==s})
        assert len(pts)==size
        names=[n for n in d if not k or d[n]['k']==k]
        edges=[(d[n]['a'],d[n]['b']) for n in names]
        health()
        for n,z in zip(names,fn(pts,edges,rad)):
            d[n]['same' if k else 'all']=z
    return d
def diff(a,b,geom=False):
    s=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,s)
    if geom:assert s['max_error']<=1e-12
    return s

def measure(folder,ks,cold):
    p=ROOT/folder;meta=load(p/'DONE.json')
    assert meta['actor_sha']==ACT
    ds=[json.loads(l) for l in (p/'decisions.jsonl').read_bytes().splitlines()]
    assert len(ds)==math.ceil(meta['steps']/100)
    for k in ks:
        assert all(d['command']['a']==d['query'] and d['command']['source']=='frozen' for d in ds[k+1:])
    with gzip.open(p/'ticks.jsonl.gz','rb') as f:lines=list(f)
    m=len(lines)
    assert m==meta['steps']<=1800
    if cold:
        first=[None,None];lo=[math.inf,math.inf];vals=[]
        for i,l in enumerate(lines,1):
            z=json.loads(l)
            assert z['step']==i and abs(z['time']-i/500)<1e-9
            assert z['entered']==ds[(i-1)//100]['command']['a']
            if i<m:assert not z['contact'] and not any(z['flags'])
            for j in (0,1):
                v=0. if 'real_circle_obs_'+str(j) in z['contact'] else z['surface'][j]
                assert v==z['gap'][j] and math.isfinite(v)
                lo[j]=min(lo[j],v)
                if v<.05 and first[j] is None:first[j]=i
            assert len(z['terms'])==10 and abs(math.fsum(z['terms'])-z['reward'])<1e-9
            vals.append(math.fsum(z['terms']))
        g={str(k):math.fsum(vals[k*100:]) for k in ks}
        safe=m==1800 and not z['contact'] and not any(first) and not z['flags'][3]
        end={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else ('arrival' if z['flags'][1] else 'timeout')
    else:
        log=list(map(json.loads,lines));z=log[-1]
        assert np.array_equal([t['step'] for t in log],np.arange(1,m+1))
        assert np.max(np.abs(np.array([t['time'] for t in log])-np.arange(1,m+1)*.002))<=1e-9
        assert np.array_equal([t['entered'] for t in log],np.repeat([d['command']['a'] for d in ds],100,axis=0)[:m])
        assert not any(t['contact'] or t['status']!='running' for t in log[:-1])
        gaps=np.asarray([t['gap'] for t in log],dtype=np.float64)
        lo=gaps.min(0).tolist()
        first=[int(v[0])+1 if v.size else None for v in [np.flatnonzero(a<.05) for a in gaps.T]]
        pay=np.array([t['reward'] for t in log]);terms=np.array([t['terms'] for t in log])
        assert terms.shape==(m,10) and abs(terms.sum(1)-pay).max()<1e-9
        g={str(k):float(pay[100*k:].sum()) for k in ks}
        end=('front','rear')[int(z['contact'][0][-1])] if z['flags'][0] else ('arrival' if z['flags'][1] else 'timeout')
        safe=bool((gaps>=.05).all() and m==1800 and end in ('arrival','timeout') and not z['flags'][3])
    assert any(z['flags']) and len(z['contact'])<=1 and z['status']==meta['status']
    assert bool(z['contact'])==bool(z['flags'][0]) and not z['flags'][3]
    assert m==1800 or z['contact']
    pre={str(k):hashlib.sha256(b''.join(lines[:100*k])).hexdigest() for k in ks}
    return dict(first=first,mm=[float(q)*1000 for q in lo],steps=m,G=g,safe=safe,end=end,prefix=pre)
def worker(cpu,work,cold,out):
    os.sched_setaffinity(0,{cpu})
    me=who();collect={};last=0
    for folder,ks in work:
        assert not (out/'STOP').exists()
        if time.monotonic()-last>.8:
            until=time.monotonic()+20
            while True:
                try:isolation.require_available();break
                except RuntimeError as err:
                    if str(err)!='Other research line overlaps Stage physical cores' or time.monotonic()>until:raise
                    time.sleep(.4)
            last=time.monotonic()
        collect[folder]=measure(folder,ks,cold)
    return me,collect
def decode(src,cold,out):
    paths=src['roots'];req={p:set() for p in set(paths.values())}
    for k,l,r,c,t in src['pairs'].values():
        req[paths[l]].add(k)
        if r:req[paths[r]].add(k)
    jobs=sorted((p,sorted(ks)) for p,ks in req.items())
    cpus=[8,9,10,11,12,13,15];proc=[];arms={}
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(7,mp_context=mp.get_context('spawn')) as ex:
        futures=[ex.submit(worker,cpu,jobs[i::7],cold,out) for i,cpu in enumerate(cpus)]
        for fut in futures:
            me,d=fut.result();proc.append(me)
            assert not arms.keys()&d.keys()
            arms.update(d)
    retire([(p['pid'],p['ticks']) for p in proc])
    assert len(arms)==704
    table={}
    for name,(k,l,r,c,t) in src['pairs'].items():
        a=arms[paths[l]];b=arms[paths[r]] if r else None
        group=[a,b] if b else [a]
        base=arms[src['natural'][c]]
        if b:assert a['prefix'][str(k)]==b['prefix'][str(k)],name
        if cold:
            lead=all(q is None or q>=100*(k+1) for z in group for q in z['first'])
            full=all(z['steps']-100*k>=300 for z in group)
            delta=b['G'][str(k)]-a['G'][str(k)] if b else None
        else:
            lead=min((j for z in group for j in z['first'] if j is not None),default=1801)-k*100>=100
            full=min(z['steps'] for z in group)>=100*(k+3)
            delta=float(np.diff([z['G'][str(k)] for z in group])[0]) if b else None
        table[name]=dict(group=t,card=c,natural=[base['end'],base['safe']],from_end=a['end'],to_end=b['end'] if b else None,
          safe0=a['safe'],safe1=b['safe'] if b else None,lead=lead,full=full,delta=delta)
    return dict(table=table,arms=arms),proc

def summarize(rows,geo):
    counts={};switch={};labels={}
    for n,o in rows.items():
        g=geo[n];s=g['same'];glob=g['all']
        timely=o['lead'] and o['full']
        ok=timely and s[4]
        flags=dict(lead=o['lead'],complete=o['full'],timely_full=timely,global_ends=glob[2],global_path=glob[3],global_line=glob[4],
           same_start=s[0]<=rad,same_finish=s[1]<=rad,same_ends=s[2],same_path=s[3],same_line=s[4],timely_full_ends=timely and s[2],eligible=ok)
        if o['delta'] is not None:
            old=o['from_end'] in ('front','rear');new=o['to_end'] in ('front','rear')
            gain=o['safe1'] and not o['safe0'];loss=o['safe0'] and not o['safe1']
            front=o['to_end']=='front';a,b=o['natural']
            flags.update(gain=gain,loss=loss,gain_timely=gain and timely,gain_line=gain and s[4],gain_eligible=gain and ok,
                aligned=gain and o['delta']>1e-10,aligned_eligible=gain and ok and o['delta']>1e-10,
                cleared=old and not new,added=not old and new,rear_to_safe=o['from_end']=='rear' and o['safe1'],
                rear_to_front=o['from_end']=='rear' and front,natural_rear_safe=a=='rear' and o['safe1'],
                natural_rear_front=a=='rear' and front,natural_safe_lost=b and not o['safe1'],
                natural_added=a in ('timeout','arrival') and new,collision_change=old!=new,
                safe_flip=gain or loss,safe_flip_eligible=(gain or loss) and ok,collision_eligible=old!=new and ok)
            for typ,valid,better,informative in [
                ('collision',old!=new,old,gain or loss),('safe',gain or loss,gain,old!=new),
                ('equal_no_contact',(gain or loss) and not old and not new,gain,False)]:
                if not valid:continue
                dg=o['delta'] if better else -o['delta']
                switch.setdefault(typ,{})[n]=dict(safer_minus_other=dg,other_cost_diff=informative,eligible=ok)
        labels[n]=flags
    for typ in ['E5','D6','N6','F6','LH','RH','N5','MEASURED']:
        names=[n for n,z in rows.items() if (z['group']==typ if typ!='MEASURED' else z['group']!='N5')]
        counts[typ]=dict(n=len(names),**{a:sum(int(labels[n][a]) for n in names) for a in labels[names[0]]})
    assert counts['MEASURED']['n']==448
    bounds={}
    for typ,sub in switch.items():
        vals=[q['safer_minus_other'] for q in sub.values()]
        bounds[typ]=dict(n=len(vals),agree=sum(g>1e-10 for g in vals),tie=sum(abs(g)<=1e-10 for g in vals),
          reverse=sum(g< -1e-10 for g in vals),max_deficit=max(0.,-min(vals)),
          other_cost_blind=sum(not q['other_cost_diff'] for q in sub.values()),
          other_cost_blind_reverse=sum(not q['other_cost_diff'] and q['safer_minus_other']< -1e-10 for q in sub.values()))
    return dict(counts=counts,bounds=bounds,labels=labels,switch=switch)
def run(role):
    out=start(role);src=load(out/'REGISTRATION.json')['source']
    if role in ('COLD_SUPPORT','MAIN_SUPPORT'):
        z=geometry(src,role=='COLD_SUPPORT')
        finish(out,role,'GEOMETRY_ONLY',edges=z,radius=rad,tick_labels_read=False)
    elif role=='SEAL':
        a,b=[out/(s+'_SUPPORT.json') for s in ('COLD','MAIN')]
        diffstat=diff(load(a)['edges'],load(b)['edges'],True)
        finish(out,role,'GEOMETRY_MATCHED',compare=diffstat,sealed={rel(f):sha(f) for f in (a,b)},tick_labels_read=False)
    elif role in ('INDEPENDENT','MAIN'):
        verify(load(out/'SEAL.json')['sealed'])
        cold=role=='INDEPENDENT'
        g=load(out/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))['edges']
        z,proc=decode(src,cold,out)
        finish(out,role,'HISTORICAL_TRAIN_ONLY',findings=z,workers=proc,seal=sha(out/'SEAL.json'),derived=summarize(z['table'],g))
    else:
        assert role=='RESULT'
        a,b=[load(out/(s+'.json')) for s in ('INDEPENDENT','MAIN')]
        comp=diff(a['findings'],b['findings']);cmp2=diff(a['derived'],b['derived'])
        # Recount the funnel by set intersections independently of the display reducer.
        rows=a['findings']['table'];g=load(out/'COLD_SUPPORT.json')['edges']
        for typ,stat in b['derived']['counts'].items():
            keys={n for n,o in rows.items() if (o['group']==typ if typ!='MEASURED' else o['group']!='N5')}
            timeok={n for n in keys if rows[n]['lead'] and rows[n]['full']}
            endpoints={n for n in keys if max(g[n]['same'][:2])<=rad}
            lines={n for n in keys if g[n]['same'][5]==1.}
            assert lines<=endpoints
            assert [len(keys),len(timeok),len(endpoints),len(lines),len(timeok&lines)]==[stat[k] for k in ('n','timely_full','same_ends','same_line','eligible')]
            if typ!='N5':
                win={n for n in keys if [rows[n]['safe0'],rows[n]['safe1']]==[False,True]}
                aligned={n for n in keys if rows[n]['delta']>1e-10}
                assert [len(win),len(win&aligned),len(win&lines&timeok&aligned)]==[stat[k] for k in ('gain','aligned','aligned_eligible')]
        finish(out,role,'RECONSTRUCTED_NO_TRAINING',compare=comp,reduction=cmp2,geometry=load(out/'SEAL.json')['compare'],
            audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),radius=rad,**b['derived'])
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:run(role)
    else:launch('T1236','t1236_handoff_feasibility',P,PRIOR,freeze,[[m,Path(__file__).name] for m in
        ('COLD_SUPPORT','MAIN_SUPPORT','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=96,pairs=448,geometry_only=32,max_files_of_ticks=704,limit=1800))

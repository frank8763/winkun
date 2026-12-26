"""T1314. Witness counts on sealed proposals only. No simulation, policy or scoring imports."""
from t1178_control import *
from t1240_response import resource
import struct,ast,collections,math
P=R/'t1313_native_zero'
Q=R/'t1312_k6_interface'

def cold_bound(out):
    z=load(Q/'COLD_IO.json')
    assert not z['labels_read']
    z=z['data']
    from t1290_motion import poolmap
    def group(name):
        rows=[j for j in z['jobs'] if j['name']==name]
        assert all(j['hist']==z['starts'][name][2] and j['id']+3000==j['branch'] and
                   j['slot']==j['id']%14 for j in rows)
        return [name,z['starts'][name][2],len(rows)]
    families=poolmap(sorted(z['starts']),group,out)
    assert len({j['id'] for j in z['jobs']})==760 and len({f[1] for f in families})==32
    # Independent integer DP. Per family 0/1/2 receipts represent none/single/paired.
    dp={(0,0):(0,0,1)}
    for _,_,count in families:
        nxt={}
        for (p,s),(lo,hi,num) in dp.items():
            for add,one in [(0,0),(1,0),(0,1)]:
                key=p+add,s+one
                x,y,n=nxt.get(key,(761,-1,0))
                nxt[key]=(min(x,lo+count*add),max(y,hi+count*add),n+num)
        dp=nxt
    rows=[[p,s,2*p+s,*dp[p,s]] for p,s in sorted(dp)]
    assert sum(r[5] for r in rows)==3**32
    return dict(families=families,table=rows,sites=len({j['site'] for j in z['jobs']}))

def main_bound(out):
    import torch as t
    resource(out)
    z=load(Q/'MAIN_IO.json')
    assert not z['labels_read'] and t.cuda.is_available()
    jobs=z['data']['jobs']
    # Use all pairwise history identities. No labels, no simulation, no model.
    hist=t.tensor([list(bytes.fromhex(j['hist'])) for j in jobs],device='cuda',dtype=t.uint8)
    assert hist.shape==(760,32)
    adj=(hist[:,None,:]==hist[None,:,:]).all(dim=-1)
    n=adj.sum(1); leaders=adj.to(t.int32).argmax(1)
    first=(leaders==t.arange(len(jobs),device='cuda')).nonzero().flatten()
    assert len(first)==32 and sorted(j['branch'] for j in jobs)==list(range(3000,3760))
    reps=first.tolist()
    assert all(j['name']==jobs[b]['name'] and j['id']==i and j['slot']==i%14 for i,(b,j) in enumerate(zip(leaders.tolist(),jobs)))
    sizes=n[first];families=sorted([jobs[b]['name'],jobs[b]['hist'],c] for b,c in zip(reps,sizes.tolist()))
    assert len({f[0] for f in families})==32
    # Exchange bound on paired cardinality: smallest/largest prefix among all families.
    def sums(v):return [0]+v.cumsum(0).tolist()
    lo=sums(sizes.sort().values);hi=sums(sizes.sort(descending=True).values)
    table=[]
    for p in range(33):
        for s in range(33-p):
            ways=math.comb(32,s)*math.comb(32-s,p)
            table.append([p,s,2*p+s,lo[p],hi[p],ways])
    resource(out)
    return dict(families=families,table=table,sites=len(set(map(lambda j:j['site'],jobs))))

def cold_evidence(out):
    # Derive required members from syntax, separately from main's byte-level inventory.
    def func(filename,name):
        tree=ast.parse((E/filename).read_text())
        return next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    key=func('t1313_zero.py','invariants')
    cols=[e.attr for e in next(n for n in ast.walk(key) if isinstance(n,ast.comprehension)).iter.elts]
    frame=func('t1091_r1_native_export.py','frame')
    fields=[n.arg for n in next(v.value for v in frame.body if isinstance(v,ast.Return)).keywords]
    assert 'acceleration' in fields
    old=load(R/'t1172_train_vertex/REGISTRATION.json')['initial']
    assert len(old)==32 and all(set(v)=={'scene','initial','limits','action'} for v in old.values())
    assert not any('warmstart' in str(x) for x in old.values())
    f=func('t1313_control.py','end')
    assert any(isinstance(z,ast.Call) and isinstance(z.func,ast.Name) and z.func.id=='health' for z in ast.walk(f.body[-1]))
    assert 'end(out,role,' in load(P/'INDEPENDENT_EXCEPTION.json')['trace']
    files=sorted(str(p.relative_to(P)) for p in P.rglob('*') if p.is_file())
    checks=['INDEPENDENT.json','MAIN.json','CHECK.json','RESULT.json']
    family_dirs=sorted(d.name for d in (P/'INDEPENDENT_native').glob('T1097*') if d.is_dir())
    assert family_dirs==sorted(old) and all(not list((P/'INDEPENDENT_native'/d).iterdir()) for d in family_dirs)
    log=(P/'INDEPENDENT_NATIVE.log').read_text().splitlines()
    assert all('qacc_warmstart' not in s and 'unchanged' not in s for s in log)
    tags=[json.loads(s.split('=',1)[1]) for s in log if s.startswith('TD3_T1_GOAL_GATE=')]
    # Toy data only. Two byte strings are internally stable. Only the hidden component changes.
    def token(i):return hashlib.sha256(struct.pack('<6d',1.,2.,3.,4.,i,6.)).hexdigest()
    a,b=token(0.),token(1.)
    cfg=load(P/'REGISTRATION.json')['details'];audit=load(P/'FAILURE_AUDIT.json')
    return dict(files=files,records=[k in files for k in checks],dirs=family_dirs,tags=len(tags),
                log_dims=sorted({v['observation_dim'] for v in tags}),unshared=[x for x in cols if x not in fields],
                missing_state=[v for v in cols if v not in fields and v=='qacc_warmstart'],
                charged=audit['preflight_charged'],capacity=[cfg['native_resets_max'],cfg['initial_queries_max']],
                toy=[a,b,a==token(0.),b==token(1.),a==b,a==a],receipt=sha(P/'RECEIPT.sha256'))

def main_evidence(out):
    import numpy as np,re
    files=[]
    for folder,dirs,names in os.walk(P):
        for name in names:files.append(str((Path(folder)/name).relative_to(P)))
    known={k[66:] for k in (P/'SHA256.txt').read_text().splitlines()}
    assert all(rel(P/k) in known or k in ('SHA256.txt','LOCAL_READBACK.json','RECEIPT.sha256') for k in files)
    actual=(P/'INDEPENDENT_NATIVE.log').read_text()
    assert 'qacc_warmstart' not in actual and 'unchanged' not in actual
    tags=re.findall(r'(?m)^TD3_T1_GOAL_GATE= (\{[^\n]+\})',actual)
    lines=(E/'t1313_zero.py').read_text().split('for a in (d.qpos,')[1].split(')')[0]
    cols=['qpos']+[x.rsplit('.',1)[-1] for x in lines.split(',')]
    frame=(E/'t1091_r1_native_export.py').read_text().split('def frame(')[1].split('def preview(')[0].split('return dict(')[1]
    names=re.findall(r'\b(\w+)=',frame)
    assert 'qacc_warmstart' not in frame and 'd.qacc[:2]' in frame
    dirs=sorted(q.name for q in (P/'INDEPENDENT_native').iterdir() if q.name.startswith('T1097-'))
    assert not any(t.startswith('INDEPENDENT_native/T1097-') for t in files)
    trace=load(P/'INDEPENDENT_EXCEPTION.json')
    assert 'resource_end=health()' in trace['trace'] and 'AssertionError' in trace['trace']
    assert load(P/'LOCAL_READBACK.json')['independent_sealed'] is False
    # Represent the two draws as arrays with a distinct fifth field. No physical reachability claim.
    v=np.array([[1,2,3,4,0,6],[1,2,3,4,1,6]],dtype='<f8')
    assert np.array_equal(v[0,:2],v[1,:2])
    ends=v.copy()
    sig=[hashlib.sha256(row.tobytes()).hexdigest() for row in v]
    stable=(v==ends).all(1).tolist()
    cfg=load(P/'REGISTRATION.json')['details']
    return dict(files=sorted(files),records=[(P/(k+'.json')).is_file() for k in ('INDEPENDENT','MAIN','CHECK','RESULT')],
                dirs=dirs,tags=len(tags),log_dims=sorted(set(json.loads(t)['observation_dim'] for t in tags)),
                unshared=[k for k in cols if k not in names],missing_state=['qacc_warmstart'],
                charged=load(P/'LOCAL_READBACK.json')['used_initializations'],capacity=[cfg[k+'_max'] for k in ('native_resets','initial_queries')],
                toy=sig+stable+[np.array_equal(v[0],v[1]),np.array_equal(v[1],ends[1])],receipt=sha(P/'RECEIPT.sha256'))

"""Can six-frame neighbours share one four-dimensional direction across perturbations?"""
from t1178_control import *
from t1316_cone import cold,rays
import math,itertools,collections
import numpy as np
B=R/'t1322_endpoint_margin'
G=R/'t1321_contour'
F=R/'t1318_observation_graph'
COST=R/'t1316_cone'
PRE='7c90fa5fdd820bc0f018b4759b6bb7f4291e7d248ef4ecbb145614464e7e1032'
ANCHOR='bc18116a55602493cea7721fd22a721610ce215e543a48864e4337fda7c6d7fc'
ARMS=['D%d%s'%(i,s) for i in range(4) for s in 'mp']

def freeze():
    pins={rel(B/'RECEIPT.sha256'):ANCHOR}
    for name in ('RECEIPT.sha256','SHA256.txt'):
        verify(pins)
        pins.update({s[66:]:s[:64] for s in (B/name).read_text().splitlines()})
    verify(pins)
    for p in [E/'t1316_cone.py',G/'SEAL.json',G/'COLD_GRAPH.json',G/'MAIN_GRAPH.json',
              *[z/(k+'.json') for z in (COST,F) for k in ('INDEPENDENT','MAIN')]]:
        assert rel(p) in pins
    reg=load(B/'REGISTRATION.json')
    ids=reg['retired']+[[z['pid'],z['ticks']] for z in map(load,[B/'REGISTRATION.json',B/'CLOSEOUT.json',*B.glob('*IDENTITY.json')])]
    return pins,ids,dict(parent=ANCHOR,arms=ARMS,nodes=8,split='TRAIN',graph=rel(G/'SEAL.json'),fixed_graph_only=True)

def components(edges,ind):
    if ind:
        blocks=[{i} for i in range(8)]
        for i,j in edges:
            u=next(x for x in blocks if i in x)
            v=next(x for x in blocks if j in x)
            if u!=v:
                u.update(v);blocks.remove(v)
        return sorted(sorted(g) for g in blocks)
    import torch as t
    a=t.eye(8,dtype=t.float64,device='cuda')
    u,v=t.tensor(edges,device=a.device).T
    a[u,v]=1.
    a=t.maximum(a,a.T)
    for _ in range(3):a=((a@a)>0).double()
    return sorted([i for i,v in enumerate(row) if v] for row in t.unique(a,dim=0).tolist())

def structure(ind):
    assert components([(0,1),(2,1),(4,3),(3,2)],ind)==[[0,1,2,3,4],[5],[6],[7]]
    old=load(G/'SEAL.json')
    path=G/('COLD_GRAPH.json' if ind else 'MAIN_GRAPH.json')
    assert not old['missing'] and sha(path)==old['graph_sha'][0 if ind else 1]
    obj=load(path)['prediction']['graphs']
    adj={k:obj[k]['nearest'] for k in ARMS}
    assert all(len(a)==8 and a==old['frozen'][k] and all(isinstance(j,int) and i!=j and 0<=j<8 for i,j in enumerate(a)) for k,a in adj.items())
    edges={k:[[i,j] for i,j in enumerate(a)] for k,a in adj.items()}
    all_edges=sum(edges.values(),[])
    gs={k:components(e,ind) for k,e in edges.items()}
    union=components(all_edges,ind)
    assert len(all_edges)==64 and max(map(len,union))<=4
    if ind:sets=sorted(list(u) for c in union for n in range(1,len(c)+1) for u in itertools.combinations(c,n))
    else:sets=sorted([i for i in c if (1<<i)&m] for c in union for m in range(1,256) if m&sum(1<<i for i in c)==m)
    assert len(sets)<=30 and all(g in sets for v in gs.values() for g in v)
    return dict(edges=all_edges,graphs=gs,union=union,subsets=sets,score_access=False)

def lock_graph(out):
    paths=[out/(r+'.json') for r in ('COLD_GRAPH','MAIN_GRAPH')]
    a,b=[load(p)['structure'] for p in paths]
    assert a==b and not a['score_access']
    return dict(frozen=a,graph_sha=[sha(p) for p in paths],scores_decoded=False)

def key(c):return ''.join(map(str,c))

def histogram(c,edges,good,ind):
    counts=collections.Counter()
    pairs=[(i,j) for i,j in edges if i in c]
    assert all(j in c for i,j in pairs)
    if ind:
        def split(rem,cost):
            if not rem:counts[cost]+=1;return
            for k in range(len(rem)):
                for tail in itertools.combinations(rem[1:],k):
                    sub=[rem[0],*tail]
                    if key(sub) not in good:continue
                    rest=[i for i in rem if i not in sub]
                    extra=sum((i in sub and j in rest) or (j in sub and i in rest) for i,j in pairs)
                    split(rest,cost+extra)
        split(c,0)
    else:
        for labels in itertools.product(range(len(c)),repeat=len(c)):
            if any(v>max(labels[:i],default=-1)+1 for i,v in enumerate(labels)):continue
            m=dict(zip(c,labels))
            if all(key([u for u in c if m[u]==j]) in good for j in set(labels)):
                counts[sum(m[i]!=m[j] for i,j in pairs)]+=1
    return [[i,n] for i,n in sorted(counts.items())]

def solve(h,q,ind):
    axes=np.eye(4)
    targets=np.concatenate((axes,-axes,q))
    cert=(cold if ind else rays)(h,targets)
    flags=[item['positive'] for item in cert]
    combined=None
    if all(flags[8:]):
        s=np.sum([z['vector'] for z in cert[8:]],axis=0)
        assert np.linalg.norm(s)>1e-12
        combined=(s/np.linalg.norm(s)).tolist()
        assert np.max(h@combined,initial=0.)<=1e-9 and np.min(q@combined)>1e-8
    return dict(flags=flags,combined=combined,cert=cert)

def fixtures(ind):
    eye=np.eye(4)
    for h,q,expected in [(eye[:0],np.zeros((1,4)),(True,False)),(eye[:2],-eye[:2],(True,True)),
        (np.r_[eye,-eye],-eye[:1],(False,False)),(np.r_[eye[:1],-eye[:1]],np.r_[-eye[:1],eye[:1]],(True,False))]:
        x=solve(h,q,ind)
        assert (any(x['flags'][:8]),x['combined'] is not None)==expected
    assert histogram([0,1,2],[(0,1),(1,2),(2,0)],{'0','1','2','02','12'},ind)==[[2,2],[3,1]]

def rows(c,base,g,ind):
    if ind:
        h={k:v for k,v in base.items() if any(k.startswith('F%02d_'%i) for i in c)}
        for i in c:
            n=math.sqrt(math.fsum(v*v for v in g[i]))
            if n>1e-12:h['R%d'%i]=[v/n for v in g[i]]
        q=[[-math.fsum(h[k][j] for k in ('F%02d_front'%i,'F%02d_rear'%i) if k in h) for j in range(4)] for i in c]
    else:
        h={};q=np.zeros((len(c),4))
        for name,v in sorted(base.items()):
            if name=='negative_G':continue
            i=int(name[1:3])
            if i in c:
                h[name]=v
                if name[4:] in ('front','rear'):q[c.index(i)]-=v
        for i in c:
            n=np.linalg.norm(g[i])
            if n>1e-12:h['R%d'%i]=(np.array(g[i])/n).tolist()
    keys=sorted(h)
    return keys,np.array([h[k] for k in keys]).reshape(-1,4),np.array(q)

def analyze(out,ind):
    fixtures(ind)
    seal=load(out/'SEAL.json')
    assert not seal['scores_decoded'] and seal['graph_sha']==[sha(out/(r+'.json')) for r in ('COLD_GRAPH','MAIN_GRAPH')]
    a=seal['frozen']
    file='INDEPENDENT.json' if ind else 'MAIN.json'
    z=load(COST/file)['evidence']
    old=load(F/file)['score']
    g=old['fold_G'];table=old['table']
    assert z['zero']==old['zero']
    proofs={};states={}
    for c in a['subsets']:
        names,h,q=rows(c,z['unit'],g,ind)
        assert all(abs(np.linalg.norm(v)-1.)<1e-9 for v in h)
        miss=[i for i in c if not any(('F%02d_'%i+t) in names for t in ['front','rear'])]
        ans=solve(h,q,ind)
        status='unestimable' if miss else 'zero' if not any(ans['flags'][:8]) else 'shared' if ans['combined'] is not None else 'partial'
        states[key(c)]=status
        proofs[key(c)]=dict(names=names,H=h.tolist(),Q=q.tolist(),missing=miss,**ans)
    good={k for k,v in states.items() if v=='shared'}
    edges=a['edges']
    pair={}
    for c in a['subsets']:
        if len(c)!=2:continue
        i,j=c
        pair[key(c)]=dict(occurrences=[edges.count(c),edges.count(c[::-1])],directed_fail=[table[i][j],table[j][i]],both=states[key(c)])
        if table[i][j] or table[j][i]:assert key(c) not in good
    bad=[c for c in a['subsets'] if key(c) not in good]
    if ind:minimum=[c for c in bad if not any(set(d)<set(c) for d in bad)]
    else:minimum=[c for c in bad if len(c)==1 or all(key([i for i in c if i!=j]) in good for j in c)]
    hist={key(c):histogram(c,edges,good,ind) for c in a['union']}
    valid='unestimable' not in states.values()
    lower=sum(rows_[0][0] for rows_ in hist.values()) if valid and all(hist.values()) else None
    by_arm={tag:[[key(c),states[key(c)]] for c in cs] for tag,cs in a['graphs'].items()}
    known=sum(table[i][j] for i,j in edges)
    assert known==1 and table[4][7] and [4,7] in edges
    s=dict(states=states,pairs=pair,by_arm=by_arm,union={key(c):states[key(c)] for c in a['union']},
        zero=z['zero'],zero_return=[i for i,v in enumerate(g) if np.linalg.norm(v)<=1e-12],minimum=minimum,
        hist=hist,lower=lower,known_directed=known,h1=valid and all(4 in c and 7 in c for c in bad),
        h2=lower==1,estimable=valid)
    return dict(proofs=proofs,summary=s)

def audit(out):
    a,b=[load(out/(r+'.json'))['analysis'] for r in ('INDEPENDENT','MAIN')]
    assert a['summary']==b['summary'] and set(a['proofs'])==set(b['proofs'])
    err=0.;violation=0.;bound=0.;count=0;upper=0
    for k,u in a['proofs'].items():
        v=b['proofs'][k]
        for name in ('names','flags','missing'):assert u[name]==v[name]
        for name in ('H','Q'):
            err=max(err,float(np.max(np.abs(np.subtract(u[name],v[name])),initial=0.)))
        assert err<=1e-9
        h=np.array(u['H']).reshape(-1,4);q=np.array(u['Q'])
        def check(vec,objective):
            d=np.array(vec)
            assert abs(np.linalg.norm(d)-1)<1e-9
            amount=float(np.max(h@d,initial=0.))
            assert amount<=1e-9 and np.min(objective@d)>1e-8
            return amount
        for c,x,y in zip(np.vstack([np.eye(4),-np.eye(4),q]),u['cert'],v['cert'],strict=True):
            count+=1
            assert x['positive']==y['positive']
            if x['positive']:
                violation=max(violation,check(x['vector'],c),check(y['vector'],c))
            else:
                w=np.array(x['dual']);assert np.all(w>=0.)
                bound=max(bound,float(np.linalg.norm(h.T@w-c)))
                assert bound<=1e-10 and y['maximum']<=1e-8
                upper+=1
        for r in (u,v):
            if r['combined'] is not None:violation=max(violation,check(r['combined'],q))
    s=a['summary']
    return dict(summary=s,joint=s['h1'] and s['h2'],checked=count,dual_count=upper,
                max_violation=violation,max_dual_residual=bound,max_input_difference=err)

if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1323','t1323_shared_cone',D/'T1323_SHARED_CONE.md',PRE,freeze,
          [[r,Path(__file__).name] for r in ('COLD_GRAPH','MAIN_GRAPH','SEAL','INDEPENDENT','MAIN','RESULT')],
          dict(MiB=32,TRAIN_only=True,updates=0,episodes=0,max_subsets=30,edges=64))
    else:
        out=start(role)
        if role in ('COLD_GRAPH','MAIN_GRAPH'):finish(out,role,'GRAPH_ONLY',structure=structure(role=='COLD_GRAPH'))
        elif role=='SEAL':finish(out,role,'STRUCTURE_SEALED',**lock_graph(out))
        elif role in ('INDEPENDENT','MAIN'):finish(out,role,'SUBSETS',analysis=analyze(out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            finish(out,role,'OFFLINE_ONLY',**audit(out))

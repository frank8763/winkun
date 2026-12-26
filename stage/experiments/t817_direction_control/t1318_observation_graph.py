"""Observation only graph first. Sealed TRAIN secants are used strictly in scoring."""
from t1178_control import *
import itertools,math,collections
import numpy as np
from t1316_cone import cold,rays
P=R/'t1315a_remaining';B=R/'t1316_cone';C7=R/'t1317_origin_conflict'
PRE='e6e5d7952f5e1af40fa71cd5f8a8f5210b4fba4978ed2febf3c049221c176a71'
ARMS=['D%d%s'%(i,s) for i in range(4) for s in 'pm']
TAGS=['first']+ARMS
def freeze():
    pins={rel(C7/'RECEIPT.sha256'):'267f7eaf7d2d33c9b4b3cd0d4e0bd64ab28ef73f176578665c54ea6e446e99bc'}
    def contents(p):return {l[66:]:l[:64] for l in p.read_text().splitlines()}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        verify(pins);pins.update(contents(C7/n))
    verify(pins)
    assert pins[rel(P/'RECEIPT.sha256')]=='e43a317fe4bff080d41fa5ef7c94abc33cc45afac565b7c331f62f41996cbae7'
    m=contents(P/'SHA256.txt')
    pins[rel(E/'t965_policy.py')]=m[rel(E/'t965_policy.py')]
    frames={}
    for p in sorted((P/'TRAIN').glob('slot*/F*/FRAMES.json')):
        n=rel(p);pins[n]=m[n]
        assert p.parent.name not in frames
        frames[p.parent.name]=n
    assert set(frames)=={'F%02d_'%i+a for i in range(8) for a in ARMS}
    reg=load(C7/'REGISTRATION.json')
    ids=reg['retired']+[[x['pid'],x['ticks']] for x in map(load,[C7/'REGISTRATION.json',C7/'CLOSEOUT.json',*C7.glob('*IDENTITY.json')])]
    return pins,ids,dict(train_frames=frames,stage='OFFLINE',prediction_inputs='59 existing channels; matched perturbations',zero_actor=True)

def graph(out,ind):
    src=load(out/'REGISTRATION.json')['source']['train_frames']
    if not ind:
        import torch as t
    first=[None]*8;windows={a:[] for a in ARMS};missing=[]
    for a in ARMS:
        for i in range(8):
            k='F%02d_'%i+a
            f=load(ROOT/src[k])['frames'][:6]
            assert f and all(r['step']==100*j and len(r['packet'])==120 for j,r in enumerate(f))
            if ind:
                x=[[1.-v for v in r['packet'][:48]]+r['packet'][48:57]+r['packet'][117:119] for r in f]
            else:
                w=t.tensor([r['packet'] for r in f],dtype=t.float64,device='cuda')
                x=t.cat((1-w[:,:48],w[:,48:57],w[:,117:119]),1).tolist()
            assert all(len(y)==59 and all(math.isfinite(z) for z in y) for y in x)
            if first[i] is None:first[i]=x[:1]
            assert first[i]==x[:1]
            if len(x)<6:missing.append(k)
            else:windows[a].append(x)
    ans={}
    for key,x in [('first',first),*windows.items()]:
        if len(x)<8:
            ans[key]=dict(distance=None,nearest=[None]*8)
            continue
        if ind:
            v=[sum(y,[]) for y in x]
            d=[[math.fsum((u-w)**2 for u,w in zip(a,b,strict=True))/len(a) for b in v] for a in v]
            nearest=[]
            for i,row in enumerate(d):
                j,k=sorted((j for j in range(8) if j!=i),key=row.__getitem__)[:2]
                nearest.append(j if row[k]-row[j]>1.e-12 else None)
        else:
            a=t.tensor(x,device='cuda',dtype=t.float64).flatten(1)
            q=(a[:,None]-a[None,:]).square().mean(2);d=q.tolist()
            q.fill_diagonal_(t.inf)
            val,ix=q.topk(2,dim=1,largest=False)
            nearest=[j[0] if u[1]-u[0]>1.e-12 else None for j,u in zip(ix.tolist(),val.tolist())]
        ans[key]=dict(distance=d,nearest=nearest)
    return dict(graphs=ans,missing=missing)
def lock_graphs(out):
    u,v=[load(out/(k+'.json'))['prediction'] for k in ('COLD_GRAPH','MAIN_GRAPH')]
    assert u['missing']==v['missing']
    err=0.
    for key in TAGS:
        p,q=[z['graphs'][key] for z in (u,v)]
        assert p['nearest']==q['nearest']
        if p['distance'] is None:assert q['distance'] is None
        else:err=max(err,float(np.abs(np.subtract(p['distance'],q['distance'])).max()))
    assert err<=1e-10
    return dict(graph_sha=[sha(out/(k+'.json')) for k in ('COLD_GRAPH','MAIN_GRAPH')],max_error=err,
      frozen={k:u['graphs'][k]['nearest'] for k in TAGS},missing=u['missing'],scores_decoded=False)

def reward(ind):
    if ind:
        r=load(P/'TRAIN_AUDIT/SEAL.json')['episodes']
        return [[math.fsum((r['F%02d_D%dp'%(j,d)]['G']-r['F%02d_D%dm'%(j,d)]['G'])/.24 for j in range(8) if j!=i)/(-7.)
                     for d in range(4)] for i in range(8)]
    import torch as t
    rows=load(P/'TRAIN_PRIMARY.json')['rows']
    assert sorted(rows)==['F%02d_D%d%s'%(i,d,s) for i in range(8) for d in range(4) for s in 'mp']
    x=t.tensor([rows[k]['G'] for k in sorted(rows)],dtype=t.float64,device='cuda').view(8,4,2)
    g=(x[:,:,0]-x[:,:,1])/.24
    return ((1.-t.eye(8,dtype=g.dtype,device=g.device))@g/7.).tolist()

def matrix(ind):
    src=load(B/('INDEPENDENT.json' if ind else 'MAIN.json'))['evidence']
    cost={k:v for k,v in src['unit'].items() if k!='negative_G'}
    G=reward(ind)
    m=np.zeros((8,8),int);details={}
    for i,j in itertools.permutations(range(8),2):
        tags=['F%02d_'%v for v in (i,j)]
        names=sorted(k for k in cost if k[:4] in tags)
        h=[cost[k] for k in names]
        g=np.array(G[i])
        if np.linalg.norm(g)>1e-12:h.append(g/np.linalg.norm(g));names.append('negG_without_query')
        H=np.array(h)
        q=[[-math.fsum(cost[k][d] for k in (tag+'front',tag+'rear') if k in cost) for d in range(4)] for tag in tags]
        assert all(any(tag+t in cost for t in ('front','rear')) for tag in tags)
        Q=np.array(q)
        ans=(cold if ind else rays)(H,Q)
        positive=[a['positive'] for a in ans]
        combined=None
        if all(positive):
            z=np.add(ans[0]['vector'],ans[1]['vector'])
            z/=np.linalg.norm(z)
            assert max(H@z)<=1e-9 and min(Q@z)>1e-8
            combined=z.tolist()
        m[i,j]=int(not all(positive))
        details[str(i)+str(j)]=dict(keys=names,H=H.tolist(),Q=q,sol=ans,positive=positive,combined=combined)
    return m,details,G,src['zero']

def permutation(m,gs,ind):
    if ind:
        freq=collections.Counter()
        edges=[(i,j,1 if k=='first' else 0,0 if k=='first' else 1) for k in TAGS for i,j in enumerate(gs[k])]
        mm=m.tolist()
        for p in itertools.permutations(range(8)):
            x=y=0
            for i,j,u,v in edges:
                if mm[p[i]][p[j]]:x+=u;y+=v
            freq[x,y]+=1
    else:
        import torch as t
        p=t.tensor(list(itertools.permutations(range(8))),device='cuda',dtype=t.long)
        a=t.tensor([gs[k] for k in TAGS],device='cuda',dtype=t.long)
        M=t.tensor(m,device='cuda',dtype=t.int32)
        val=M[p[:,None,:],p[:,a]].sum(2)
        hist=t.bincount(val[:,0]*65+val[:,1:].sum(1),minlength=585).tolist()
        freq={(i//65,i%65):n for i,n in enumerate(hist) if n}
    assert sum(freq.values())==40320
    return [[x,y,n] for (x,y),n in sorted(freq.items())]

def score(out,ind):
    seal=load(out/'SEAL.json')
    assert seal['scores_decoded'] is False and seal['graph_sha']==[sha(out/(k+'.json')) for k in ('COLD_GRAPH','MAIN_GRAPH')]
    gs=seal['frozen']
    m,details,G,zero=matrix(ind)
    hit={k:[None if j is None else int(m[i,j]) for i,j in enumerate(gs[k])] for k in TAGS}
    complete=all(None not in row for row in hit.values())
    hist=permutation(m,gs,ind) if complete else None
    return dict(table=m.tolist(),fold_G=G,certificates=details,conflict=hit,hist=hist,zero=zero)

def check(out):
    x,y=[load(out/(k+'.json'))['score'] for k in ('INDEPENDENT','MAIN')]
    for k in ('table','conflict','hist','zero'):assert x[k]==y[k]
    assert np.max(np.abs(np.subtract(x['fold_G'],y['fold_G'])))<=1e-9
    dual=0.;viol=0.
    for k,p in x['certificates'].items():
        q=y['certificates'][k]
        assert p['keys']==q['keys'] and p['positive']==q['positive']
        for r in ('H','Q'):assert np.max(np.abs(np.subtract(p[r],q[r])))<=1e-9
        H=np.array(p['H']);Q=np.array(p['Q'])
        for j,ok in enumerate(p['positive']):
            if ok:
                for f in (p,q):
                    u=np.array(f['sol'][j]['vector'])
                    assert abs(np.linalg.norm(u)-1)<1e-9 and Q[j]@u>1e-8
                    viol=max(viol,float((H@u).max()))
            else:
                a=np.array(p['sol'][j]['dual']);assert np.min(a)>=0
                dual=max(dual,float(np.linalg.norm(Q[j]-H.T@a)))
        if all(p['positive']):
            for f in (p,q):
                z=np.array(f['combined'])
                assert abs(np.linalg.norm(z)-1)<1e-9 and min(Q@z)>1e-8
                viol=max(viol,float(max(H@z)))
    assert dual<=1e-10 and viol<=1e-9
    h=x['conflict'];hist=x['hist']
    base=sum(z==1 for z in h['first']);late=sum(z==1 for a in ARMS for z in h[a])
    whole=[i for i in range(8) if all(h[k][i]==0 for k in ARMS)]
    perms=None if hist is None else dict(total=sum(n for a,b,n in hist),late_at_most=sum(n for a,b,n in hist if b<=late),
       delta_at_least=sum(n for a,b,n in hist if a*8-b>=8*base-late),first_at_most=sum(n for a,b,n in hist if a<=base))
    return dict(incompatible=[k for k,v in x['certificates'].items() if not all(v['positive'])],hits=h,
        first_conflicts=base,six_conflicts=late,all_eight_compatible=whole,permutations=perms,
        missing=[(k,i) for k,v in h.items() for i,j in enumerate(v) if j is None],
        audit=dict(dual_bound=dual,violation=viol),hypothesis=(hist is not None and late==0 and base*8>late))

if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1318','t1318_observation_graph',D/'T1318_OBSERVATION_GRAPH.md',PRE,freeze,
            [[r,Path(__file__).name] for r in ('COLD_GRAPH','MAIN_GRAPH','SEAL','INDEPENDENT','MAIN','RESULT')],
            dict(MiB=32,episodes=0,updates=0,origins=8,permutations=40320,TRAIN_only=True))
    else:
        out=start(role)
        if role in ('COLD_GRAPH','MAIN_GRAPH'):finish(out,role,'LABEL_FREE',prediction=graph(out,role=='COLD_GRAPH'))
        elif role=='SEAL':finish(out,role,'FROZEN_BEFORE_SCORE',**lock_graphs(out))
        elif role in ('INDEPENDENT','MAIN'):finish(out,role,'FOLD_CERTIFICATES',score=score(out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            finish(out,role,'OFFLINE_ONLY',**check(out))

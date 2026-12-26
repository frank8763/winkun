"""A single, fixed continuous scan comparison on sealed TRAIN only."""
from t1178_control import *
import math,numpy as np,itertools,collections
B=R/'t1320_ray_transition'
OLD=R/'t1318_observation_graph'
PRE='5655ce29799bd16cc8198f1c4386357b3a79c33004dd973426f23584300dfc3d'
ANCHOR='18f45e8801d9cfa8ee6e2c08587b3d470816efec533bc619622df9b41f1c99de'
ARMS=['D%d%s'%(d,s) for d in range(4) for s in 'pm']
TAGS=['first']+ARMS

def freeze():
    pins={rel(B/'RECEIPT.sha256'):ANCHOR}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        verify(pins)
        pins.update({s[66:]:s[:64] for s in (B/n).read_text().splitlines()})
    verify(pins)
    reg=load(B/'REGISTRATION.json')
    frames=reg['source']['train_frames']
    assert len(frames)==64 and all(p in pins and '/TRAIN/' in p and p.endswith('/FRAMES.json') for p in frames.values())
    ids=reg['retired']+[[x['pid'],x['ticks']] for x in map(load,[B/'REGISTRATION.json',B/'CLOSEOUT.json',*B.glob('*IDENTITY.json')])]
    return pins,ids,dict(train_frames=frames,parent=ANCHOR,rule='adjacent polyline, symmetric, fixed angular radians',unfitted=True)

def cpu_point(a,b):
    h=math.radians(270/47)
    def d(k):
        delta=a[k]-b[k]
        vals=[]
        for l in [k-1,k+1]:
            if 0<=l<48:
                slope=b[l]-b[k]
                t=min(1.,max(0.,delta*slope/(slope*slope+h*h)))
                vals.append((t*h)**2+(delta-t*slope)**2)
        return min(vals)
    return math.fsum(d(k) for k in range(48))

def cpu(x):
    res=[]
    for u in x:
        line=[]
        for v in x:
            s=math.fsum(.5*(cpu_point(a,b)+cpu_point(b,a))+math.fsum((a[k]-b[k])**2 for k in range(48,59))
                        for a,b in zip(u,v,strict=True))
            line.append(s/(59*len(u)))
        res.append(line)
    return np.asarray(res)

def cuda(x):
    import torch as t
    a=t.as_tensor(np.asarray(x),device='cuda',dtype=t.float64)
    h2=(1.5*t.pi/47.)**2
    y=a[...,:48]
    d=y[:,None]-y[None]
    def bound(delta,slope):
        p=delta*slope
        r=slope.square()+h2
        return t.where(p<=0,delta.square(),t.where(p>=r,h2+(delta-slope).square(),delta.square()*h2/r))
    dy=y.diff(dim=-1)[None]
    l=t.nn.functional.pad(bound(d[...,1:],-dy),(1,0),value=t.inf)
    r=t.nn.functional.pad(bound(d[...,:47],dy),(0,1),value=t.inf)
    forward=t.minimum(l,r).sum(-1)
    other=(a[:,None,:,48:]-a[None,:,:,48:]).square().sum(-1)
    return ((other+(forward+forward.transpose(0,1))*.5).mean(-1)/59.).cpu().numpy()

def synthetic(fn):
    x=np.zeros((8,1,59))
    x[1,0,:48]=.5
    x[2,0,0]=1.
    x[3,0,47]=1.
    x[4,0,22]=1.
    x[5,0,23]=1.
    x[6,0,52]=.75
    x[7,0,:48]=1.
    z=fn(x.tolist())
    h=1.5*math.pi/47
    assert np.max(np.abs(z-z.T))<=1e-12 and np.max(abs(z.diagonal()))<1e-12
    assert abs(z[0,1]-12./59)<1e-12 and abs(z[0,7]-48./59)<1e-12
    assert abs(z[0,6]-.75**2/59)<1e-12
    assert abs(z[2,3]-(1.+h*h/(1+h*h))/59)<1e-12
    assert abs(z[4,5]-2*h*h/(1+h*h)/59)<1e-12 and z[4,5]<z[2,3]
    assert np.all(z<=(x[:,None]-x[None,:]).reshape(8,8,59).__pow__(2).mean(-1)+1e-12)

def graph(out,ind):
    fn=cpu if ind else cuda
    synthetic(fn)
    frames=load(out/'REGISTRATION.json')['source']['train_frames']
    first=[None]*8;seq={k:[] for k in ARMS};missing=[]
    for arm in ARMS:
        for i in range(8):
            key='F%02d_'%i+arm
            f=load(ROOT/frames[key])['frames'][:6]
            assert f and all(v['step']==j*100 and len(v['packet'])==120 for j,v in enumerate(f))
            if ind:
                q=[[1.-v for v in p[:48]]+p[48:57]+p[117:119] for p in [s['packet'] for s in f]]
            else:
                z=np.array([s['packet'] for s in f])
                q=np.concatenate([1.-z[:,:48],z[:,48:57],z[:,117:119]],axis=1).tolist()
            assert np.isfinite(q).all() and all(0<=y<=1 for row in q for y in row[:48])
            if first[i] is None:first[i]=q[:1]
            assert first[i]==q[:1]
            if len(f)==6:seq[arm].append(q)
            else:missing.append(key)
    old=load(OLD/('COLD_GRAPH.json' if ind else 'MAIN_GRAPH.json'))['prediction']['graphs']
    ans={}
    for tag,x in [('first',first),*seq.items()]:
        if len(x)!=8:
            ans[tag]=dict(nearest=[None]*8,second=[None]*8,distance=None)
            continue
        d=fn(x)
        assert np.isfinite(d).all() and np.all(d>=0.) and np.max(np.abs(d-d.T))<=1e-10
        assert abs(d.diagonal()).max()<=1e-10 and np.max(d-np.array(old[tag]['distance']))<=1e-10
        if ind:idx=[sorted([j for j in range(8) if i!=j],key=lambda j:d[i,j])[:2] for i in range(8)]
        else:
            a=d.copy();np.fill_diagonal(a,np.inf)
            idx=np.argsort(a,axis=1,kind='stable')[:,:2].tolist()
        nearest=[j if d[i,k]-d[i,j]>1e-12 else None for i,(j,k) in enumerate(idx)]
        ans[tag]=dict(nearest=nearest,second=[k for j,k in idx],distance=d.tolist())
    return dict(graphs=ans,missing=missing,score_access=False)

def seal_graph(out):
    u,v=[load(out/(k+'.json'))['prediction'] for k in ('COLD_GRAPH','MAIN_GRAPH')]
    assert u['missing']==v['missing'] and not u['score_access'] and not v['score_access']
    err=0.
    for k in TAGS:
        a=u['graphs'][k];b=v['graphs'][k]
        assert a['nearest']==b['nearest'] and a['second']==b['second']
        if a['distance'] is None:assert b['distance'] is None
        else:err=max(err,float(np.abs(np.subtract(a['distance'],b['distance'])).max()))
    assert err<=1e-10
    return dict(frozen={k:u['graphs'][k]['nearest'] for k in TAGS},graph_sha=[sha(out/(k+'.json')) for k in ('COLD_GRAPH','MAIN_GRAPH')],
                missing=u['missing'],max_error=err,score_access=False)

def permutation(m,old,new,ind):
    if ind:
        pairs=[(i,old[k][i],new[k][i]) for k in ARMS for i in range(8)]
        freq=collections.Counter()
        for p in itertools.permutations(range(8)):
            a=b=0
            for i,j,k in pairs:
                r=m[p[i]]
                a+=r[p[j]];b+=r[p[k]]
            freq[a,b]+=1
    else:
        import torch as t
        p=t.tensor(list(itertools.permutations(range(8))),device='cuda',dtype=t.long)
        z=t.tensor([[g[k] for k in ARMS] for g in (old,new)],device='cuda',dtype=t.long)
        M=t.tensor(m,device='cuda',dtype=t.int32)
        v=M[p[:,None,None,:],p[:,z]].sum((2,3))
        hist=t.bincount(65*v[:,0]+v[:,1],minlength=4225).tolist()
        freq={(i//65,i%65):n for i,n in enumerate(hist) if n}
    assert sum(freq.values())==40320
    return [[i,j,n] for (i,j),n in sorted(freq.items())]

def score(out,ind):
    lock=load(out/'SEAL.json')
    assert lock['graph_sha']==[sha(out/(k+'.json')) for k in ('COLD_GRAPH','MAIN_GRAPH')] and not lock['score_access']
    new=lock['frozen'];base=load(OLD/'SEAL.json')['frozen']
    if ind:
        c=load(OLD/'INDEPENDENT.json')['score']['certificates']
        assert len(c)==56
        m=[[int(i!=j and not all(c[str(i)+str(j)]['positive'])) for j in range(8)] for i in range(8)]
    else:m=load(OLD/'MAIN.json')['score']['table']
    assert sum(map(sum,m))==6
    data={}
    for k in TAGS:
        data[k]=[[i,j,l,m[i][j],None if l is None else m[i][l]] for i,(j,l) in enumerate(zip(base[k],new[k],strict=True))]
    hist=None if any(None in a for a in new.values()) else permutation(m,base,new,ind)
    return dict(table=m,comparisons=data,hist=hist)

def verdict(out):
    a,b=[load(out/(k+'.json'))['verdict'] for k in ('INDEPENDENT','MAIN')]
    assert a==b
    def group(tags):
        d={k:[] for k in ['fixed','lost','persist','missing','kept','changed']}
        for tag in tags:
            for i,j,k,x,y in a['comparisons'][tag]:
                s='F%02d_'%i+tag
                dest='missing' if y is None else ('persist' if x else 'lost') if y else 'fixed' if x else 'kept'
                d[dest].append(s)
                if k is not None and k!=j:d['changed'].append(s)
        d['old_conflicts']=sum(q[3] for t in tags for q in a['comparisons'][t])
        d['new_conflicts']=len(d['lost'])+len(d['persist'])
        return d
    start=group(['first']);six=group(ARMS)
    assert start['old_conflicts']==2 and six['old_conflicts']==8
    good=[i for i in range(8) if all(a['comparisons'][k][i][4]==0 for k in ARMS)]
    valid=not start['missing'] and not six['missing']
    n=six['new_conflicts']
    stat=None
    if valid:
        hist=a['hist']
        stat=dict(total=40320,at_most=sum(w for old,new,w in hist if new<=n),
                  net_at_least=sum(w for old,new,w in hist if old-new>=8-n))
    return dict(first=start,six=six,whole_origin=good,permutations=stat,all_pass=bool(valid and not start['lost'] and not six['lost'] and not n and len(good)==8))
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1321','t1321_contour',D/'T1321_CONTOUR.md',PRE,freeze,
          [[r,Path(__file__).name] for r in ('COLD_GRAPH','MAIN_GRAPH','SEAL','INDEPENDENT','MAIN','RESULT')],
          dict(MiB=32,episodes=0,updates=0,TRAIN_only=True,permutations=40320))
    else:
        out=start(role)
        if role in ('COLD_GRAPH','MAIN_GRAPH'):finish(out,role,'OBS_ONLY',prediction=graph(out,role=='COLD_GRAPH'))
        elif role=='SEAL':finish(out,role,'FROZEN_BEFORE_SCORE',**seal_graph(out))
        elif role in ('INDEPENDENT','MAIN'):finish(out,role,'PAIRED',verdict=score(out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            finish(out,role,'OFFLINE_ONLY',**verdict(out))

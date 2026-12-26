"""Read-only decomposition of sealed TRAIN distances. No simulator, policy or scoring labels."""
from t1178_control import *
import math, numpy as np
B=R/'t1318_observation_graph'
PRE='9d099e5d2b243c9feda2a8c27e6dc984e88f80dbb30c8b1b2f924796c50269c2'
ANCHOR='9731e83ebeb852739899c36af797db7a7b596aaab9abb38af42931558a634d72'
ARMS=['D%d%s'%(d,s) for d in range(4) for s in 'pm']
BLOCKS=['rays','goal','motion','previous']
def freeze():
    pins={rel(B/'RECEIPT.sha256'):ANCHOR}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        verify(pins)
        pins.update({s[66:]:s[:64] for s in (B/n).read_text().splitlines()})
    for f,h in [('t1315_cold.py','1c41325e3b6ff7885678119f6b4b00aa81e059544eb09f487c12496b62d9e243'),('t1091_r1_cold.py','1d4fee91552ab75cfb0a2cf08fb1ca970376bfbebc941a03b89cfa096eb3f4ac')]:
        pins[rel(E/f)]=h
    verify(pins)
    reg=load(B/'REGISTRATION.json')
    frames=reg['source']['train_frames']
    assert len(frames)==64 and all(f in pins and '/TRAIN/' in f and f.endswith('/FRAMES.json') for f in frames.values())
    ids=reg['retired']+[[x['pid'],x['ticks']] for x in map(load,[B/'REGISTRATION.json',B/'CLOSEOUT.json',*B.glob('*IDENTITY.json')])]
    return pins,ids,dict(train_frames=frames,parent=ANCHOR,blocks=BLOCKS,columns=['first','cross','change_square','mean_square','variance','t0','t1','t2','t3','t4','t5'])

def scalar(q,v):
    ans=[]
    for rng in (range(48),range(48,53),range(53,57),range(117,119)):
        lines=[]
        for k in rng:
            a=[(1.-p[k])-(1.-r[k]) if k<48 else p[k]-r[k] for p,r in zip(q,v,strict=True)]
            b=a[0];ds=[u-b for u in a];avg=math.fsum(a)/6.
            lines.append([b*b,2*b*math.fsum(ds)/6.,math.fsum(w*w for w in ds)/6.,
              avg*avg,math.fsum((u-avg)**2 for u in a)/6.]+[u*u for u in a])
        ans.append([math.fsum(z)/59 for z in zip(*lines)])
    return np.array(ans)
def cuda(x):
    import torch as t
    u=t.tensor(x,device='cuda',dtype=t.float64)
    y=t.cat((1-u[...,:48],u[...,48:57],u[...,117:119]),dim=-1)
    z=y[:,None]-y[None,:]
    first=z[:,:,0];avg=z.mean(2);sq=z.square();m2=sq.mean(2)
    moment=t.stack((first.square(),2*first*(avg-first),m2+first.square()-2*first*avg,
              avg.square(),m2-avg.square()),2)
    stack=t.cat([moment,sq],2)
    return t.stack([s.sum(-1)/59. for s in stack.split([48,5,4,2],dim=-1)],2).cpu().numpy()
def test(ind):
    z=np.zeros((4,6,120))
    z[1,:,0]=1.;z[2,:,48]=[1,-1]*3;z[3,0,117]=2.
    if not ind:batch=cuda(z)
    def at(j):return scalar(z[0],z[j]) if ind else batch[0,j]
    a,b,c=map(at,[1,2,3])
    np.testing.assert_allclose((a[0,:5]*59),[1,0,0,1,0],atol=1e-12)
    np.testing.assert_allclose(b[1,:5]*59,[1,-2,2,0,1],atol=1e-12)
    assert (a-c)[:,0].sum()<0 and (a-c)[:,5:].sum()>0
def read(src,k):
    f=load(ROOT/src[k])['frames'][:6]
    if len(f)<6:return None
    assert all(s['step']==100*j and len(s['packet'])==120 for j,s in enumerate(f))
    return [s['packet'] for s in f]
def compute(out,ind):
    test(ind)
    src=load(out/'REGISTRATION.json')['source']['train_frames']
    pred=load(B/('COLD_GRAPH.json' if ind else 'MAIN_GRAPH.json'))['prediction']['graphs']
    seal=load(B/'SEAL.json')['frozen']
    data={};missing=[];errors=[]
    for arm in ARMS:
        x=[read(src,'F%02d_'%i+arm) for i in range(8)]
        if any(z is None for z in x):
            missing.append(arm);continue
        batch=None if ind else cuda(x)
        for i in range(8):
            key='F%02d_'%i+arm
            d=pred[arm]['distance'][i];f=pred['first']['distance'][i]
            others=[j for j in range(8) if i!=j]
            if ind:
                order=sorted(others,key=d.__getitem__)
                w,r=order[:2]
            else:
                order=np.asarray(others)[np.argsort(np.asarray(d)[others],kind='stable')].tolist()
                w,r=order[0],order[1]
            old=seal['first'][i]
            if old is None or seal[arm][i] is None or d[r]-d[w]<=1e-12 or d[order[2]]-d[r]<=1e-12:
                missing.append(key);continue
            assert w==seal[arm][i]==pred[arm]['nearest'][i] and old==pred['first']['nearest'][i]
            vals={j:scalar(x[i],x[j]) if ind else batch[i,j] for j in others}
            comparisons={}
            for j in order[1:]:
                delta=vals[j]-vals[w]
                sums=delta.sum(0);time=delta[:,5:]
                assert np.isfinite(delta).all()
                err=[abs(sums[0]-(f[j]-f[w])),abs(sums[5:].mean()-(d[j]-d[w])),
                     np.max(abs(delta[:,:3].sum(1)-time.mean(1))),np.max(abs(delta[:,3:5].sum(1)-time.mean(1)))]
                errors.extend(map(float,err))
                cum=np.cumsum(time,axis=1)/np.arange(1,7)
                comparisons[str(j)]=dict(terms=delta.tolist(),prefix=cum.tolist(),relative=float((d[j]-d[w])/d[j]))
            data[key]=dict(winner=w,runner=r,old=old,comparisons=comparisons)
    err=max(errors,default=0.)
    assert err<=1e-10
    return dict(data=data,missing=missing,identity_error=err)
def inspect(out):
    l,r=[load(out/(n+'.json'))['evidence'] for n in ('INDEPENDENT','MAIN')]
    assert l['missing']==r['missing'] and l['data'].keys()==r['data'].keys()
    err=0.;total=0;rows={}
    def dominant(x):
        m=max(x);w=[t for t,v in zip(BLOCKS,x) if m-v<=1e-12]
        return w[0] if len(w)==1 else 'tie'
    for k,x in l['data'].items():
        y=r['data'][k]
        assert all(x[a]==y[a] for a in ('old','runner','winner')) and x['comparisons'].keys()==y['comparisons'].keys()
        for j,a in x['comparisons'].items():
            b=y['comparisons'][j];total+=1
            for n in ('terms','prefix','relative'):
                err=max(err,float(np.abs(np.subtract(a[n],b[n])).max()))
        def detail(j):
            v=x['comparisons'][str(j)]
            mat=np.asarray(v['terms']);s=mat.sum(0)
            prefix=np.array(v['prefix']).sum(0)
            six=mat[:,5:].mean(1)
            return dict(first=float(s[0]),cross=float(s[1]),change_square=float(s[2]),persistent=float(s[3]),temporal=float(s[4]),
                margin=float(six.sum()),relative=v['relative'],dominant=dominant(six),gain_block=dominant(six-mat[:,0]),
                by_block=six.tolist(),by_block_change=(six-mat[:,0]).tolist(),prefix=prefix.tolist(),
                positive_from=next((i for i in range(6) if min(prefix[i:])>1e-12),None),
                mean_dominates=bool(s[3]>abs(s[4])+1e-12))
        rows[k]=dict(winner=x['winner'],old=x['old'],runner=x['runner'],second=detail(x['runner']),
           against_old=None if x['old']==x['winner'] else detail(x['old']))
    assert err<=1e-10
    focus=[v for k,v in rows.items() if k.startswith('F04_')]
    ok=len(focus)==8 and all(v['winner']==7 and v['second']['first']>1e-12 and v['second']['mean_dominates'] for v in focus)
    return dict(hypothesis=None if l['missing'] else ok,missing=l['missing'],comparisons=total,max_error=err,
          identity_error=max(l['identity_error'],r['identity_error']),rows=rows)
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1319','t1319_sensor_margin',D/'T1319_SENSOR_MARGIN.md',PRE,freeze,
             [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','RESULT')],dict(MiB=32,episodes=0,updates=0,TRAIN_only=True,comparisons=384))
    else:
        out=start(role)
        if role=='RESULT':finish(out,role,'OFFLINE_ONLY',**inspect(out))
        else:
            assert role in ('INDEPENDENT','MAIN')
            finish(out,role,'DECOMPOSED',evidence=compute(out,role=='INDEPENDENT'))

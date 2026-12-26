"""Unlabelled, fixed-graph, two-ended contrast audit using T1321 TRAIN packets."""
from t1178_control import *
import numpy as np, math, itertools
B=R/'t1321_contour'
PRE='a96a61b67f21bd3e6d745e7297926a4698c47424c25e1edf804dc355ce571640'
ANCHOR='c841ed7cba8efaac19eb8ffa45776df530f9c468826881ab57dc33113353d494'
EPS=1.e-12
TOL=1.e-10
PAIRS=[(i,d,j,k) for i in range(8) for d in range(4)
       for j,k in itertools.combinations([u for u in range(8) if u!=i],2)]
# shape for per-channel squared distances [direction,query,candidate,qsign,csign,tick,channel]
# contrast last dimension [mm,mp,pm,pp,A,B,Q,C,I]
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
    return pins,ids,dict(train_frames=frames,parent=ANCHOR,rule='fixed T1321 graph and cross-sign distance attribution',unfitted=True)


def cpu_cell(pair):
    x,y=pair
    step=math.pi*1.5/47.
    def project(a,b):
        total=(a-b)**2
        for u,v in [(slice(1,None),slice(None,-1)),(slice(None,-1),slice(1,None))]:
            rise=b[...,v]-b[...,u]
            delta=a[...,u]-b[...,u]
            w=np.clip(delta*rise/(rise*rise+step*step),0.,1.)
            total[...,u]=np.minimum(total[...,u],(delta-w*rise)**2+(step*w)**2)
        return total
    a=x[:,None,:,:48];b=y[None,:,:,:48]
    c=.5*(project(a,b)+project(b,a))
    other=np.square(x[:,None,:,48:]-y[None,:,:,48:])
    return np.concatenate((c,other),axis=-1)/59.

def scalar(out,files):
    import concurrent.futures
    def read(d,i):
        branches=[]
        for s in 'mp':
            src=load(ROOT/files['F%02d_D%d%s'%(i,d,s)])['frames'][:6]
            assert [v['step'] for v in src]==list(range(0,600,100))
            cells=[]
            for row in src:
                z=row['packet']
                assert len(z)==120 and all(0.<=r<=1. for r in z[:48])
                cells.append([1.-r for r in z[:48]]+z[48:57]+z[117:119])
            branches.append(cells)
        return np.array(branches)
    cores=iter([8,9,10,11,12,13,15])
    def pin():
        os.sched_setaffinity(0,{next(cores)})
    with concurrent.futures.ThreadPoolExecutor(max_workers=7,initializer=pin) as pool:
        x=np.array(list(pool.map(lambda arg:read(*arg),itertools.product(range(4),range(8))))).reshape(4,8,2,6,59)
        assert np.isfinite(x).all() and np.all(x[:,:,:,0]==x[0,:,0,0][None,:,None,:])
        cells=list(pool.map(cpu_cell,[(x[d,i],x[d,j]) for d in range(4) for i in range(8) for j in range(8)]))
    raw=np.array(cells).reshape(4,8,8,2,2,6,59)
    # Four channel blocks. Use the two possible endpoint substitution orders explicitly.
    def split(v):
        return np.stack([v[...,:48].sum(-1),v[...,48:53].sum(-1),v[...,53:57].sum(-1),v[...,57:].sum(-1)],-1)
    records=[]
    for i,d,j,k in PAIRS:
        l,r=split(raw[d,i,j]),split(raw[d,i,k])
        delta=l-r
        mm,mp,pm,pp=[delta[a,b] for a,b in ((0,0),(0,1),(1,0),(1,1))]
        terms=np.stack([mm,mp,pm,pp,l[1,1]-l[0,0],r[0,0]-r[1,1],
                        ((pm-mm)+(pp-mp))/2,((mp-mm)+(pp-pm))/2,(pp-pm)-(mp-mm)],-1)
        records.append(terms)
    return raw,np.array(records)

def tensor(files):
    import torch as t
    def arr(z):
        delta=z[:,:,None,:,None,:,:]-z[:,None,:,None,:,:,:]
        h2=(t.pi*270/180/47)**2
        diff=delta[...,:48]
        tgt=z[:,None,:,None,:,:,:48]
        def segment(v,m):
            s=v*m
            q=h2+m.square()
            return t.where(s<=0,v.square(),t.where(s>=q,h2+(v-m).square(),v.square()*h2/q))
        slope=tgt[...,1:]-tgt[...,:-1]
        left=t.nn.functional.pad(segment(diff[...,1:],-slope),(1,0),value=t.inf)
        right=t.nn.functional.pad(segment(diff[...,:-1],slope),(0,1),value=t.inf)
        u=t.minimum(left,right)
        return t.cat([(u+u.permute(0,2,1,4,3,5,6))*.5,delta[...,48:].square()],-1)/59.
    check_synthetic(lambda z:arr(t.tensor(z[None],device='cuda',dtype=t.float64))[0,0,1].cpu().numpy())
    data=np.empty((4,8,2,6,59))
    for name,p in files.items():
        arm,tag=name.split('_')
        f=load(ROOT/p)['frames'][:6]
        assert len(f)==6 and all(u['step']==100*n for n,u in enumerate(f))
        packet=np.asarray([u['packet'] for u in f])
        assert packet.shape==(6,120)
        data[int(tag[1]),int(arm[1:]),int(tag[2]=='p')]=packet[:,list(range(57))+[117,118]]
    x=t.tensor(data,device='cuda',dtype=t.float64)
    assert t.isfinite(x).all() and x[...,:48].amin()>=0 and x[...,:48].amax()<=1
    assert (x[:,:,:,0]==x[0,:,0,0][None,:,None,:]).all()
    raw=arr(x)
    groups=t.stack([v.sum(-1) for v in t.split(raw,[48,5,4,2],dim=-1)],dim=-1)
    i,d,j,k=t.tensor(PAIRS,device='cuda').T
    l=groups[d,i,j].flatten(1,2)
    r=groups[d,i,k].flatten(1,2)
    z=t.cat((l,r),1).permute(0,2,3,1)
    mat=t.tensor([[1,0,0,0,-1,0,0,0],[0,1,0,0,0,-1,0,0],[0,0,1,0,0,0,-1,0],[0,0,0,1,0,0,0,-1],
                  [-1,0,0,1,0,0,0,0],[0,0,0,0,1,0,0,-1],
                  [-.5,-.5,.5,.5,.5,.5,-.5,-.5],[-.5,.5,-.5,.5,.5,-.5,.5,-.5],
                  [1,-1,-1,1,-1,1,1,-1]],device='cuda',dtype=t.float64)
    terms=(z[...,None,:]*mat).sum(-1)
    return raw.cpu().numpy(),terms.cpu().numpy()

def check_synthetic(fn):
    z=np.zeros((2,2,6,59))
    z[1,0,0,:48]=.5
    z[1,0,1,48]=.25
    z[0,0,2,0]=1.;z[1,0,2,47]=1.
    z[0,1,3,57]=.4
    v=fn(z).sum(-1)*59.
    h=1.5*math.pi/47
    assert abs(v[0,0,0]-12)<TOL and abs(v[0,0,1]-.0625)<TOL
    assert abs(v[0,0,2]-(1.+h*h/(1.+h*h)))<TOL
    assert abs(v[1,0,3]-.16)<TOL and abs(v[0,1,3])<TOL and not v[:,:,4:].any()

def analyze(out,role):
    files=load(out/'REGISTRATION.json')['source']['train_frames']
    assert set(files)=={'F%02d_D%d%s'%(i,d,s) for i in range(8) for d in range(4) for s in 'mp'}
    if role=='INDEPENDENT':
        check_synthetic(lambda z:cpu_cell(z))
        raw,t=scalar(out,files)
        old=load(B/'COLD_GRAPH.json')['prediction']['graphs']
    else:
        raw,t=tensor(files)
        old=load(B/'MAIN_GRAPH.json')['prediction']['graphs']
    assert raw.shape==(4,8,8,2,2,6,59) and t.shape==(672,6,4,9)
    assert np.isfinite(raw).all() and np.isfinite(t).all() and raw.min()>=0
    assert abs(raw-raw.transpose(0,2,1,4,3,5,6)).max()<=TOL
    assert abs(t[:,0,:,4:]).max()<TOL
    step=raw.sum(-1)
    err=0.;changes=[]
    for d in range(4):
        nn=[]
        for a,s in enumerate('mp'):
            v=step[d,:,:,a,a].mean(-1)
            ref=old['D%d%s'%(d,s)]
            err=max(err,float(abs(v-ref['distance']).max()),float(abs(step[d,:,:,a,a,0]-old['first']['distance']).max()))
            np.fill_diagonal(v,np.inf)
            assert (np.sort(v,axis=1)[:,1]-v.min(1)>EPS).all() and v.argmin(1).tolist()==ref['nearest']
            nn.append(ref['nearest'])
        changes.extend([[i,d,u,v] for i,(u,v) in enumerate(zip(*nn)) if u!=v])
    assert err<=TOL
    assert abs(t[...,3]-t[...,0]-t[...,4]-t[...,5]).max()<TOL
    assert abs(t[...,3]-t[...,0]-t[...,6]-t[...,7]).max()<TOL
    assert abs(t[...,3]-t[...,1]-t[...,2]+t[...,0]-t[...,8]).max()<TOL
    summed=t.sum(2)
    i,d,j,k=np.array(PAIRS).T
    assert abs(summed[...,:4]-(step[d,i,j]-step[d,i,k]).reshape(-1,4,6).transpose(0,2,1)).max()<TOL
    if role=='INDEPENDENT':
        prefixes=np.asarray([[[math.fsum(row[:n,c])/n for c in range(9)] for n in range(1,7)] for row in summed])
        h1=[];h2=[];flips=[];ties=[]
        for n,v in enumerate(prefixes[:,-1]):
            mm,mp,pm,pp,a,b,q,c,inter=v
            if min(abs(mm),abs(pp))<=EPS:ties.append(n)
            elif (mm>0)!=(pp>0):flips.append(n)
            if mm<-EPS and pp>EPS and a>abs(b)+EPS and pp-a<-EPS:h1.append(n)
            if pm>EPS and mp<-EPS and q>abs(c)+EPS:h2.append(n)
    else:
        prefixes=np.cumsum(summed,axis=1)/np.arange(1,7)[None,:,None]
        mm,mp,pm,pp,a,b,q,c,inter=prefixes[:,-1].T
        ties=np.where(np.minimum(abs(mm),abs(pp))<=EPS)[0].tolist()
        flips=np.where(((mm<-EPS)&(pp>EPS))|((mm>EPS)&(pp<-EPS)))[0].tolist()
        h1=np.where((mm<-EPS)&(pp>EPS)&(a-abs(b)>EPS)&(a-pp>EPS))[0].tolist()
        h2=np.where((pm>EPS)&(mp<-EPS)&(q-abs(c)>EPS))[0].tolist()
    cum=prefixes*np.arange(1,7)[None,:,None]
    assert abs(np.diff(cum,axis=1,prepend=np.zeros_like(cum[:,:1]))-summed).max()<TOL
    hashes={}
    for key,arr in [('distance',raw),('contrast',t),('prefix',prefixes)]:
        p=out/(role+'_'+key+'.npy')
        with p.open('xb') as f:
            np.save(f,arr,allow_pickle=False);f.flush();os.fsync(f.fileno())
        assert np.array_equal(np.load(p,allow_pickle=False),arr)
        hashes[rel(p)]=sha(p)
    idx=PAIRS.index((4,1,0,7))
    findings=dict(nn_changes=changes,flips=flips,ties=ties,h1=h1,h2=h2,focus_index=idx,
                  focus_h1=idx in h1,focus_h2=idx in h2,pair_order=PAIRS)
    finish(out,role,'FIXED_GRAPH_ONLY',arrays=hashes,findings=findings,graph_error=err,
           focus_step=summed[idx].tolist(),focus_prefix=prefixes[idx].tolist(),
           focus_blocks=t[idx].mean(0).tolist(),score_access=False)

def result(out):
    a,b=[load(out/(k+'.json')) for k in ('INDEPENDENT','MAIN')]
    assert a['findings']==b['findings'] and not a['score_access'] and not b['score_access']
    err={};arr={}
    for r in [a,b]:verify(r['arrays'])
    for k in ['distance','contrast','prefix']:
        x,y=[np.load(out/(z+'_'+k+'.npy'),allow_pickle=False) for z in ('INDEPENDENT','MAIN')]
        err[k]=float(abs(x-y).max())
        assert err[k]<=TOL
        arr[k]=x
    f=a['findings'];ix=f['focus_index']
    assert f['pair_order'][ix]==[4,1,0,7]
    v=arr['distance'][1,4,[0,7]]
    delta=(v[0,1,1]-v[1,1,1])-(v[0,0,0]-v[1,0,0])
    assert abs(delta.sum(-1)-arr['contrast'][ix,:,:,4:6].sum((1,2))).max()<=TOL
    finish(out,'RESULT','ATTRIBUTION_ONLY',max_difference=err,graph_errors=[a['graph_error'],b['graph_error']],
           h1=f['focus_h1'],h2=f['focus_h2'],joint=f['focus_h1'] and f['focus_h2'],focus_index=ix,
           step=a['focus_step'],prefix=a['focus_prefix'],blocks=a['focus_blocks'],
           channel_delta=delta.mean(0).tolist(),nn_changes=f['nn_changes'],flips=len(f['flips']),
           ties=len(f['ties']),margin_pairs=len(PAIRS),score_access=False)
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1322','t1322_endpoint_margin',D/'T1322_ENDPOINT_MARGIN.md',PRE,freeze,
          [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','RESULT')],
          dict(MiB=32,episodes=0,updates=0,TRAIN_only=True,pairs=672,directed_comparisons=896))
    else:
        out=start(role)
        if role=='RESULT':result(out)
        else:analyze(out,role)

"""T1148. Frozen DEVELOPMENT scores. No policy evaluation, updates, or action selection."""
import fcntl, json, math, os
from itertools import combinations
from collections import defaultdict
from pathlib import Path
from t1148_io import x,R,O,BASE,REG,MAN,DEV,SUP,S,U,V,H,check,run,get
from t1093_gpu import UUID,smi
MODES='ABCN'

def mincost(y,q,m):
    fixed=sorted((i for i in range(len(y)) if m>>i&1),key=q.__getitem__)
    free=sorted(set(range(len(y)))-set(fixed),key=y.__getitem__)
    d=[[100]*(len(free)+1) for _ in range(len(fixed)+1)]
    d[0][0]=0
    for i in range(len(d)):
        for j in range(len(free)+1):
            prev=fixed[:i]+free[:j]
            if i<len(fixed):
                d[i+1][j]=min(d[i+1][j],d[i][j]+sum(y[k]>y[fixed[i]] for k in prev))
            if j<len(free):
                d[i][j+1]=min(d[i][j+1],d[i][j]+sum(y[k]>y[free[j]] for k in prev))
    return d[-1][-1]

def segment(t,src,dst,cloud,r):
    # Distances along a unit ray. Intersect closed disks, then walk the interval union.
    v=dst-src
    norm=t.linalg.vector_norm(v,dim=1)
    unit=v/norm.masked_fill(norm==0,1)[:,None]
    w=cloud[None,:,:]-src[:,None,:]
    proj=(w*unit[:,None,:]).sum(2)
    perp=w[:,:,0]*unit[:,None,1]-w[:,:,1]*unit[:,None,0]
    square=r*r-perp.square()
    half=t.sqrt(square.clamp_min(0))
    bounds=t.stack((proj-half,proj+half),dim=-1)
    bounds[square<0]=float('inf')
    closest=t.linalg.vector_norm(dst[:,None,:]-cloud[None,:,:],dim=2).amin(1).tolist()
    ok=[]
    for length,d,arcs in zip(norm.tolist(),closest,bounds.tolist(),strict=True):
        if length==0:
            ok.append(d<=r)
            continue
        right=0.
        for lo,hi in sorted(arcs):
            if lo>right:break
            right=max(right,hi)
        ok.append(right>=length)
    return closest,ok

def collect(g):
    split=x.read(S/'split_manifest.json')
    train=[];dev=[];seen=set();groups=defaultdict(dict)
    with MAN.open('rb') as f:
        for n,b in enumerate(f,1):
            if b'"split":"TRAIN"' not in b and b'"split":"DEVELOPMENT"' not in b:continue
            if n%64==0:check(g)
            z=json.loads(b);h=z.pop('row_hash')
            assert h==x.digest(z) and h not in seen
            seen.add(h);z['row_hash']=h
            assert z['label_hash']==x.digest(z['label']) and z['action_hash']==x.digest(z['action_normalized'])
            fam=z['layout_family_id'];p=z['split']
            assert fam in split[p] and x.partition(fam)==p and z['eligible_regression']==z['label']['full']
            if p=='TRAIN':train.append(z)
            else:
                assert p=='DEVELOPMENT'
                dev.append(z)
                if z['decision_index']==5:
                    name=z['start_id'];i=z['branch']
                    assert i not in groups[name] and z['episode_id']==name+'-B'+str(i)
                    groups[name][i]=z
    assert (n,len(train),len(dev),len(groups))==(4437,2214,837,27)
    assert len({z['layout_family_id'] for z in dev})==12
    for a in groups.values():
        assert sorted(a)==list(range(9)) and len({z['observation_hash'] for z in a.values()})==1
        assert all(z['query']==a[0]['action_normalized'] for z in a.values())
    train=[z for z in train if z['eligible_regression']]
    assert len(train)==709
    return train,dev,groups

def geometry(g,stack,train,dev,groups):
    sup=x.read(SUP);r=get('REGISTRATION')['d_max']
    cloud=sorted({tuple(z['action_normalized']) for z in train})
    early=sorted({tuple(z['action_normalized']) for z in train if z['decision_index']==5})
    assert list(map(list,cloud))==sup['train_actions'] and len(cloud)==677 and sup['rank']==644 and sup['d_max']==r
    ref={q['row_hash']:q['distance'] for q in sup['queries'] if q['split']=='DEVELOPMENT'}
    assert len(ref)==837
    for p in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
        h=stack.enter_context(p.open('rb'));fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def safe():
        g.check(True);check(g)
        assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    safe();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    def vec(a):return t.tensor(a,dtype=t.float64,device='cuda')
    for L,out in [(3.,False),(2.,True),(0.,True)]:
        assert segment(t,vec([[0.,0.]]),vec([[L,0.]]),vec([[0.,0.],[L,0.]]),1.)[1]==[out]
    safe();c=vec(cloud)
    d=t.linalg.vector_norm(c[:,None,:]-c[None,:,:],dim=2)
    d.fill_diagonal_(float('inf'))
    radius=d.amin(1).kthvalue(644).values.item()
    assert abs(radius-r)<=1e-12 and d.is_cuda
    all_dist=t.linalg.vector_norm(vec([z['action_normalized'] for z in dev])[:,None,:]-c[None,:,:],dim=2).amin(1).tolist()
    at5=[z for z in dev if z['decision_index']==5]
    assert len(at5)==243
    nearest,continuous=segment(t,vec([groups[z['start_id']][0]['action_normalized'] for z in at5]),
                              vec([z['action_normalized'] for z in at5]),vec(early),r)
    safe()
    masks={};dist={};steps=defaultdict(lambda:[0,0]);err=0.
    for z,a in zip(dev,all_dist,strict=True):
        h=z['row_hash'];err=max(err,abs(a-ref[h]))
        assert (a<=r)==(ref[h]<=r)
        masks[h]=[a<=r];dist[h]=[a]
        s=steps[str(z['decision_index'])];s[0]+=1;s[1]+=int(a>r)
    for z,b,ok in zip(at5,nearest,continuous,strict=True):
        h=z['row_hash'];dist[h].append(b);masks[h].extend([b<=r,ok])
        assert masks[h][0]>=masks[h][1]>=masks[h][2]
    assert err<=1e-12 and sum(s[1] for s in steps.values())==44
    x.write(O/'MASKS.json',masks)
    return masks,dist,dict(steps),len(early),radius,err,t.cuda.max_memory_allocated()

def bins():
    return {p:{t+str(n):[0,0] for n in range(3) for t in 'SD'} for p in 'ABC'}

def combine(a,b):
    v=[1000]*(len(a)+len(b)-1)
    for i,u in enumerate(a):
        for j,w in enumerate(b):v[i+j]=min(v[i+j],u+w)
    return v

def compute(g,groups,masks):
    pred=x.read(DEV);scores={z['id']:z for z in pred}
    assert len(scores)==len(pred)==243
    crosses={'all':bins(),'local':bins()};pairs={};by={};curves={p:[0] for p in MODES};maxerr=0.
    for name,a in sorted(groups.items()):
        check(g);y=[];q=[];flags=[];end=[]
        for i in range(9):
            row=a[i];z=scores.pop(row['episode_id']);label=row['label']
            assert z['end']==label['end'] and z['end'] in ('timeout','collision')
            maxerr=max(maxerr,abs(z['truth']-label['rtg']))
            y.append(z['truth']);q.append(z['pred']['split']);end.append(z['end'])
            flags.append(masks[row['row_hash']])
        assert all(map(math.isfinite,y+q))
        constraint={p:sum(1<<i for i in range(9) if flags[i][j]) for j,p in enumerate('ABC')}
        constraint['N']=511
        for i,j in combinations(range(9),2):
            assert abs(y[i]-y[j])>1e-10 and q[i]!=q[j]
            err=(y[i]-y[j])*(q[i]-q[j])<0
            local=i in (0,5,6,7,8) and j>=5
            tag='S' if end[i]==end[j] else 'D'
            nums=[int(u)+int(v) for u,v in zip(flags[i],flags[j],strict=True)]
            pairs[f'{name}:{i}{j}']=[local,tag,err,*nums]
            for scope in (['all','local'] if local else ['all']):
                for p,num in zip('ABC',nums,strict=True):
                    cell=crosses[scope][p][tag+str(num)];cell[0]+=1;cell[1]+=int(err)
        table=[mincost(y,q,k) for k in range(512)]
        by[name]={}
        for p,m in constraint.items():
            v=[100]*(m.bit_count()+1)
            for k,value in enumerate(table):
                if k&m==k:
                    cost=m.bit_count()-k.bit_count()
                    v[cost]=min(v[cost],value)
            assert v==sorted(v,reverse=True) and v[-1]==0
            by[name][p]=v;curves[p]=combine(curves[p],v)
    assert not scores and maxerr<=1e-8 and len(pairs)==972 and sum(z[0] for z in pairs.values())==270
    assert sum(z[2] for z in pairs.values())==curves['N'][0]==88
    bounds={}
    for p,v in curves.items():
        err=sum(crosses['all'][p][s+'2'][1] for s in 'SD') if p!='N' else 88
        assert err<=v[0]<=88 and v[-1]==0
        bounds[p]=dict(fixed=len(v)-1,loose=972-err,exact=972-v[0],extra=next(i for i,z in enumerate(v) if z<=48))
    return dict(pairs=pairs,by_start=by),dict(cross=crosses,bounds=bounds,curves=curves),maxerr

def correction():
    episodes={k:v for k,v in x.read(H/'CASES.json')['episodes'].items() if k.startswith('T1097-')}
    old=x.read(V/'RESULT.json')['pairs'];earlier=x.read(U/'RESULT.json')['pairs']
    paths=[p for z in old for p in z['sources']]
    assert len(episodes)==648 and len(old)==len(earlier)==28 and len(paths)==56
    assert {z['pair'] for z in old}=={z['pair'] for z in earlier}
    assert all(abs(math.fsum(z['total_by_term'].values())-z['safe_return'])<=1e-10 for z in old)
    unique={Path(p).parent.name for p in paths}
    return dict(all_episodes=len(episodes),record_lines=sum(e[2] for e in episodes.values()),
        post500=sum(e[2]-500 for e in episodes.values()),uses=len(paths),unique=len(unique),starts=len({z['start'] for z in old}),
        timeout=sum(episodes[k][0]=='timeout' for k in unique),qualified=sum(bool(episodes[k][1]) for k in unique),
        nonpositive={str(h):sorted(z['pair'] for z in earlier if z['F_h'+str(h)]['pred_diff_m']<=0) for h in (100,200,300)},
        positive_return=sum(z['return_delta']>1e-10 for z in old),recorded_cap=x.read(V/'REGISTRATION.json')['limits']['steps'])

def main(g,stack):
    assert set(O.iterdir())=={REG}
    x.write(O/'START.json',dict(reg=x.sha(REG),**BASE,**x.identity()))
    assert [mincost([0,1,2],[2,1,0],m) for m in (7,0,5)]==[3,0,2]
    train,dev,groups=collect(g)
    masks,dist,steps,k5,radius,err,peak=geometry(g,stack,train,dev,groups)
    freeze=x.sha(O/'MASKS.json')
    cases,summary,rtge=compute(g,groups,masks);check(g)
    summary.update(steps=steps,k5_unique=k5,legacy=correction())
    x.write(O/'CASES.json',dict(distances=dist,**cases))
    stats=g.stats();stats['gpu']=True
    x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),
          masks=freeze,summary=summary,radius=radius,contract_diff=err,rtg_diff=rtge,peak_bytes=peak,gpu_uuid=UUID,
          fixtures=6,resources=stats,**BASE,**x.identity()))
    print(summary['bounds'],summary['legacy'],x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)

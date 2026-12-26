"""T1144: frozen single-decision contrasts. No model or simulator imports."""
from t1144_io import x,O,R,S,REG,BASE,run,check,get
from t1093_gpu import smi,UUID
import json,gzip,hashlib,os,fcntl,math,itertools
from collections import defaultdict,Counter
import numpy as np
corners=np.asarray([[.16,.07],[.16,-.9],[.76,.07],[.76,-.9]],dtype='f4').tolist()
def continuous(ranges):
    right=0.
    for a,b in sorted(ranges):
        if a>right:return False
        right=max(right,b)
        if right>=1:return True
    return False
def margin(first,t):return first is None or first-t>=100
def positive(n,contact):return 1 if contact and n<=300 else 0 if n>=300 else None
def test():
    assert continuous([(0,.5),(.5,1)]) and not continuous([(0,.4),(.6,1)])
    assert not continuous([(.5,.5)]) and continuous([(-1.,1.)])
    assert not margin(699,600) and margin(700,600) and not .05<.05
    assert [positive(n,True) for n in [99,300,301]]==[1,1,0] and positive(299,False) is None
def decode(path,key,actor):
    tag,label=key.split(':');card=label[:-3];b=int(label[-1]);k=int(tag[1]);p=x.ROOT/path
    done=x.read(p.with_name('DONE.json'));ds=[json.loads(u) for u in p.read_bytes().splitlines()]
    assert done['name']==card and done['b']==b and done['actor_sha']==actor and len(ds)>max(k,5)
    with gzip.open(p.with_name('ticks.jsonl.gz')) as f:raw=list(f)
    tt=[json.loads(v) for v in raw];n=len(tt)
    assert len(ds)==(n+99)//100 and n==done['steps']<=1800 and (n==1800 or tt[-1]['contact'])
    for j,d in enumerate(ds):
        a=d['frame'];u=d['command'];q=d['query']
        assert j==d['k'] and a['step']==100*j and len(a['packet'])==120 and abs(a['time']-.2*j)<1e-10
        force=4 if tag=='F6' and 1<=j<=5 else b if j==k else 0
        assert u==(dict(a=corners[force-1],source='fixed') if force else dict(a=q,source='frozen'))
        assert np.float32(q).tolist()==q and len(q)==2
        if j:
            assert a['previous']==ds[j-1]['command']['a'] and a['previous_count']==100 and a['time']==tt[j*100-1]['time']
            assert d['action_hash']==x.digest(u['a']) and d['observation_hash']==x.digest([v['frame']['packet'] for v in ds[max(0,j-5):j+1]])
    assert all(v['step']==i+1 and v['entered']==ds[i//100]['command']['a'] and len(v['terms'])==10 and abs(sum(v['terms'])-v['reward'])<1e-10
               and (i+1==n or (v['status']=='running' and not v['contact'])) for i,v in enumerate(tt))
    err=max(abs(v['time']-v['step']*.002) for v in tt);assert err<=1e-10
    end={():'timeout',('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear'}[tuple(tt[-1]['contact'])]
    assert tt[-1]['status']==done['status']==('timeout' if end=='timeout' else 'collision')
    gaps=np.array([v['gap'] for v in tt]);assert np.isfinite(gaps).all() and gaps.shape==(n,2)
    first=[int(np.argmax(r<.05))+1 if np.any(r<.05) else None for r in gaps.T]
    J=min((v for v in first if v is not None),default=None)
    def prefix(j):
        return x.digest([hashlib.sha256(b''.join(raw[:100*j])).hexdigest(),ds[:j],ds[j]['frame'],ds[j]['query']])
    def readout(j):
        t=j*100;d=ds[j];z=done['rows'][j-1];a=z['horizons'][-1];r=z['r1']
        assert z['step']==t and z['k']==j and z['time']==d['frame']['time']
        full=n>=t+300;hit=positive(n-t,end!='timeout');window=gaps[t:t+300]
        assert a['n']==r['observed_steps']==len(window) and a['full']==r['window_complete']==r['eligible_regression']==r['eligible_brier']==full
        assert a['y']==r['y_collision']==hit and a['cause']==(end if hit else None)
        assert a['prior_below']==(gaps[:t].min(0)<.05).tolist() and a['first_below_steps']==[int(np.argmax(y<.05))+1 if (y<.05).any() else None for y in window.T]
        assert max(abs(v-r[key+'_clearance_m']) for key,v in zip(['front','rear'],window.min(0)))<1e-10
        G=math.fsum(v['reward'] for v in tt[t:]);assert abs(G-z['rtg'])<1e-8
        return dict(u=d['command']['a'],obs=d['observation_hash'],prefix=prefix(j),first=first,steps=n,end=end,
            prior_min=float(gaps[:t].min()),whole_min=gaps.min(0).tolist(),pass50=J is None and end=='timeout',
            lead=None if J is None else J-t,early=margin(J,t),pre=J is None or J>t,full=full,hit=hit,G=G,
            censored=[v is None and n<1800 for v in first],window_unknown=[not full and not (z<.05).any() for z in window.T])
    sig=prefix(5)
    alt=ds[5]['command']['a']==corners[3] and all(d['command']['source']=='frozen' for d in ds[6:])
    return readout(k),readout(5) if tag=='N6' and not b else None,sig,alt,hashlib.sha256(b''.join(raw)).hexdigest(),err,len(ds)
def background():
    rows=defaultdict(list);n=0
    with (S/'manifest.jsonl').open('rb') as f:
        for i,line in enumerate(f,1):
            if b'"split":"TRAIN"' not in line:continue
            a=json.loads(line);n+=1
            assert a['split']==x.partition(a['layout_family_id'])=='TRAIN'
            if a['eligible_regression']:
                assert a['label']['observed_steps']==300 and a['label']['full']
                rows[tuple(a['action_normalized'])].append((a['decision_index'],a['layout_family_id'],a['observation_hash']))
    c=x.read(S/'support_contract.json');pts=sorted(rows)
    assert (i,n,sum(map(len,rows.values())),len(pts))==(4437,2214,709,677)
    assert list(map(list,pts))==c['train_actions'] and c['rank']==644 and c['d_max']==.0618029965255788
    return pts,[rows[p] for p in pts]
def gpu(g,stack,data,edges):
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def safe():
        check(g);assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    safe();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t
    stack.enter_context(t.inference_mode())
    make=lambda z:t.tensor(z,dtype=t.float64,device='cuda')
    pts,src=background();P=make(pts);U=make([d['u'] for d in data.values()])
    def dist(y):return t.cdist(y,P,compute_mode='donot_use_mm_for_euclid_dist')
    loo=dist(P);loo.fill_diagonal_(math.inf);r=loo.amin(1).sort().values[643].item()
    radius=get('REGISTRATION')['radius'];assert abs(r-radius)<1e-12
    A=dist(U);assert A.is_cuda and A.dtype==t.float64 and t.isfinite(A).all()
    idx={key:i for i,key in enumerate(data)};at={k:{i for i,z in enumerate(src) if any(a==k for a,_,_ in z)} for k in [4,5,6]}
    for (key,d),v in zip(data.items(),A.cpu().numpy(),strict=True):
        k=int(key[1]);ids=np.flatnonzero(v<=radius).tolist();near=[a for i in ids for a in src[i]]
        same=[u for u in near if u[0]==k]
        d['support']=dict(minimum=float(v.min()),same_min=min((float(v[i]) for i in at[k]),default=None),
            global_n=len(near),same_n=len(same),exact_n=sum(u[2]==d['obs'] for u in same),
            families=sorted({u[1] for u in same}),indices=sorted({u[0] for u in near}))
    safe()
    ix=t.tensor([[idx[u],idx[v]] for u,v in edges.values()],device='cuda')
    start=U[ix[:,0]];vec=U[ix[:,1]]-start;length=vec.norm(dim=1,keepdim=True)
    assert (length>0).all()
    axis=vec/length;off=P[None,:,:]-start[:,None,:]
    center=(off*axis[:,None,:]).sum(-1);perp=off[:,:,0]*axis[:,1:2]-off[:,:,1]*axis[:,:1]
    half=(radius**2-perp**2).clamp_min(0).sqrt()
    mask=(perp.abs()<=radius)&(center+half>=0)&(center-half<=length)
    bounds=t.stack(((center-half)/length,(center+half)/length),-1).cpu().numpy()
    used=mask.cpu().numpy();safe()
    for i,(key,(l,h)) in enumerate(edges.items()):
        ids=np.flatnonzero(used[i]).tolist()
        edges[key]=[continuous([bounds[i,j].tolist() for j in ids if selection is None or j in selection]) for selection in [None,at[int(key[1])]]]
    return r,t.cuda.max_memory_allocated()
def compare(a,b,lines,k,entry=False):
    p,q=a['support'],b['support']
    other=[a] if entry else [a,b]
    flags=[a['u']!=b['u'],k>=5,all(d['pre'] for d in other),all(d['early'] for d in other),all(d['full'] for d in other),
           bool(p['global_n'] and q['global_n']),bool(p['same_n'] and q['same_n'])]
    detail=dict(flags=flags,line=lines,shared=bool(set(p['families'])&set(q['families'])),exact=bool(p['exact_n'] and q['exact_n']))
    if entry:return detail
    assert a['prefix']==b['prefix'] and a['obs']==b['obs']
    alive=int(a['end']=='timeout')-int(b['end']=='timeout')
    passed=int(a['pass50'])-int(b['pass50'])
    delta=a['G']-b['G'];sg=int(delta>1e-10)-int(delta< -1e-10)
    return dict(**detail,delta=delta,contact=alive,clear=passed,clear_free=passed if a['end']==b['end']=='timeout' else 0,sign=sg)
def summary(data,edges,matched):
    out={};gates=Counter()
    for tag in ['F6','N6','N4','N5']:
        group={k:v for k,v in edges.items() if k.startswith(tag)}
        z={};arms={}
        for j in ([0,4] if tag=='N5' else range(5)):
            rows=[v for k,v in data.items() if k.startswith(tag) and k.endswith(str(j))]
            assert len(rows)==32
            arms[str(j)]=dict(same=sum(d['support']['same_n']>0 for d in rows),covered=sum(d['support']['global_n']>0 for d in rows),
                exact=sum(d['support']['exact_n']>0 for d in rows),indices=sorted({u for d in rows for u in d['support']['indices']}))
            if tag=='N5' and j:continue
            arms[str(j)].update({k:sum(bool(r[k]) for r in rows) for k in ('pre','early','full','pass50','hit')})
            arms[str(j)].update(short_hit=sum(r['hit']==1 and not r['full'] for r in rows),rear=sum(r['end']=='rear' for r in rows),front=sum(r['end']=='front' for r in rows))
            if j:
                ctr=Counter()
                for key,v in data.items():
                    if key.startswith(tag) and key.endswith(str(j)) and data[key[:-1]+'0']['end']=='rear':
                        ctr[v['end']]+=1;ctr['pass50']+=int(v['pass50'])
                        if tag!='F6':gates['rear']+=int(v['pass50'])
                arms[str(j)]['from_rear']=dict(ctr)
        for outcome in (['all'] if tag=='N5' else ['all','contact','clear','clear_free']):
            rs=[v for v in group.values() if outcome=='all' or v[outcome]]
            f=[v['flags'] for v in rs];ok=[v for v in rs if all(v['flags'])]
            vals=dict(n=len(rs),individual=[sum(u[j] for u in f) for j in range(7)],funnel=[sum(all(u[:j+1]) for u in f) for j in range(7)],
                global_line=sum(r['line'][0] for r in rs),same_line=sum(r['line'][1] for r in rs),shared=sum(r['shared'] for r in rs),
                exact=sum(r['exact'] for r in rs),joint_line=sum(r['line'][1] for r in ok),joint_exact=sum(r['exact'] for r in ok))
            if outcome!='all':
                for key,part in [('G',rs),('joint_G',ok)]:vals[key]=[sum(v[outcome]*v['sign']==s for v in part) for s in [1,0,-1]]
                gates[outcome]+=len(ok)
            z[outcome]=vals
        out[tag]=dict(arms=arms,groups=z)
    out['gates']=dict(joint=bool(gates['contact'] and gates['clear_free']),rear=bool(gates['rear']),N5=out['N5']['groups']['all']['funnel'][-1]==32)
    out['matches']=sum(map(len,matched.values()))
    return out
def main(g,stack):
    assert set(O.iterdir())=={REG};reg=get('REGISTRATION')
    x.write(O/'START.json',dict(reg=x.sha(REG),**BASE,**x.identity()));test()
    data={};targets={};mapped=defaultdict(list);natural={};n=frames=0;clock=0.
    for ix,(key,path) in enumerate(sorted(reg['paths'].items())):
        if ix%80==0:print('archived',ix,'of 480')
        check(g);d,e,sig,alt,dig,err,m=decode(path,key,reg['actor'])
        n+=d['steps'];frames+=m;clock=max(clock,err);data[key]=d;card=key[3:-3]
        if alt:mapped[card,sig].append(key)
        if key.endswith('B0') and key[0]=='N':
            assert natural.setdefault(card,dig)==dig
        if e:
            targets[card]=e['prefix'];data['N5:'+card+'-B0']=e
            data['N5:'+card+'-B4']=dict(u=corners[3],obs=e['obs'])
    assert (n,frames,len(data),len(targets),len(natural))==(669350,6792,544,32,32)
    matches={c:sorted(mapped[c,v]) for c,v in targets.items()}
    pairs={}
    for tag in ['F6','N6','N4','N5']:
        for c in targets:
            for i,j in ([(0,4)] if tag=='N5' else itertools.combinations(range(5),2)):
                root=tag+':'+c
                pairs[root+':'+str(i)+str(j)]=(root+'-B'+str(i),root+'-B'+str(j))
    assert len(pairs)==992
    links=pairs.copy();r,peak=gpu(g,stack,data,links)
    edges={k:compare(data[l],data[h],links[k],int(k[1]),k.startswith('N5')) for k,(l,h) in pairs.items()}
    result=summary(data,edges,matches);check(g)
    x.write(O/'CASES.json',dict(arms=data,pairs=edges,alternatives=matches))
    x.write(O/'RESULT.json',dict(reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),status='COMPLETE',
        summary=result,lines=n,frames=frames,clock_error=clock,loo=r,peak_bytes=peak,gpu_uuid=UUID,
        resources=g.stats(),**BASE,**x.identity()))
    print('complete',result['gates'],result['matches'],x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)

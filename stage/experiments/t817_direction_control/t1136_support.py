"""Single held-drive feasibility check on locked records only. No policy or dynamics."""
import math,hashlib,json,itertools,gzip,fcntl
from collections import defaultdict
from pathlib import Path
import numpy as np
from t1136_io import x,O,H,S,R,V,REG,BASE,run,check,retired,verify
def f32(a):return np.asarray(a,dtype=np.float32).astype(float).tolist()
def union(lo,hi,intervals):
    head=lo;gaps=[]
    for left,right in sorted(intervals):
        if right<lo or left>hi:continue
        if left>head:gaps.append(left-head)
        head=max(head,right)
    if hi>head:gaps.append(hi-head)
    return [len(gaps),sum(gaps,0.),max(gaps,default=0.)]
def synthetic():
    assert union(0,1,[(0,.5),(.5,1)])==[0,0.,0.]
    assert union(0,1,[(-.2,.25),(.75,1.1)])==[1,.5,.5]
    assert union(0,1,[(0,1),(0,1)])==[0,0.,0.]
    assert union(0,1,[(0,.5),(.5,.5)])==[1,.5,.5]
    return 4
def inputs(reg,g):
    cards=x.read(H/'REGISTRATION.json')['cards']
    rows={};index=defaultdict(list);bycard=defaultdict(list)
    frames=lines=0;early=[];clock=0.
    for loc in reg['inventory']:
        check(g);p=x.ROOT/loc;name=p.parent.name.rsplit('-B',1)[0]
        if p.parents[3]!=H:name+='_O'
        bycard[name].append(loc)
        with p.open('rb') as f:ds=list(map(json.loads,itertools.islice(f,7)))
        frames+=len(ds);pack=[]
        for j,d in enumerate(ds):
            a=d['frame'];pack.append(a['packet'])
            assert j==d['k'] and a['step']==j*100 and len(pack[j])==120
            clock=max(clock,abs(a['time']-j*.2))
            assert len(d['command']['a'])==len(d['query'])==2
            assert f32(d['command']['a'])==d['command']['a'] and f32(d['query'])==d['query']
            if j:
                assert d['action_hash']==x.digest(d['command']['a']) and d['observation_hash']==x.digest(pack[-6:])
                assert f32(a['previous'])==ds[j-1]['command']['a'] and a['previous_count']==100
        if len(ds)<7:early.append(loc);continue
        dig=hashlib.sha256()
        with gzip.open(p.with_name('ticks.jsonl.gz'),'rb') as f:
            for _ in range(600):dig.update(next(f));lines+=1
        frame=x.digest([d['frame'] for d in ds]);query=x.digest([d['query'] for d in ds])
        past=x.digest([d['command']['a'] for d in ds[:6]])
        sig=(name,frame,query,past,dig.hexdigest())
        index[sig].append(loc)
        rows[loc]=(sig,ds[6]['query'],ds[6]['command'],[d['command']['a'] for d in ds[:6]],ds[0]['query'])
        assert cards[name]['split']=='TRAIN'
    assert lines<=403200 and frames<=4704 and clock<=1e-10
    data={}
    for k,path in sorted(reg['targets'].items()):
        sig,base,command,past,initial=rows[path]
        assert sig[0]==k[:-2] and command==dict(a=base,source='frozen')
        assert past==[initial]+[f32([.76,(-.9 if k[-1]=='L' else .9)])]*5
        new=f32([reg['drive'],base[1]])
        assert np.float32(new[1]).tobytes()==np.float32(base[1]).tobytes()
        alts=[]
        for other in sorted(index[sig]):
            if other==path:continue
            c=rows[other][2]['a']
            alts.append(dict(path=other,command=c,candidate=c==new,same_drive=c[0]==new[0],same_turn=c[1]==new[1]))
        data[k]=dict(path=path,prefix=list(sig),same_card_files=len(bycard[sig[0]]),alternatives=alts,
            original=base,candidate=new,change=new[0]-base[0],unchanged_turn=True)
    return data,dict(early=sorted(early),frames=frames,tick_lines=lines,clock_error=clock)
def background(g):
    sets=defaultdict(list);train=total=full=0
    with (S/'manifest.jsonl').open('rb') as f:
        for line in f:
            total+=1
            if b'"split":"TRAIN"' not in line:continue
            j=json.loads(line);train+=1
            assert j['split']==x.partition(j['layout_family_id'])=='TRAIN'
            if not j['eligible_regression']:continue
            assert j['label']['observed_steps']==300 and j['label']['full'];full+=1
            sets[tuple(j['action_normalized'])].append((j['layout_family_id'],j['decision_index']))
    assert (total,train,full,len(sets))==(4437,2214,709,677)
    contract=x.read(S/'support_contract.json')
    assert sorted(sets)==list(map(tuple,contract['train_actions']))
    return contract,[sets[u] for u in sorted(sets)]
def score(dev,data,c,source):
    t=dev.t;r=c['d_max'];pts=dev.tensor(c['train_actions'])
    actions=dev.tensor([[d['original'],d['candidate']] for d in data.values()])
    def dist(u):return t.cdist(u,pts,compute_mode='donot_use_mm_for_euclid_dist')
    loo=dist(pts);loo.fill_diagonal_(float('inf'))
    radius=float(loo.amin(1).sort().values[643]);assert abs(radius-r)<1e-12 and c['rank']==644
    vals=dist(actions.flatten(0,1)).view(128,2,677)
    assert vals.is_cuda and vals.dtype==t.float64 and t.isfinite(vals).all()
    # Intersect disks with the fixed steering line, without generating test actions.
    ds=actions[:,0,1:2]-pts[None,:,1]
    on=ds.abs()<=r
    width=((r*r-ds*ds).clamp_min(0)).sqrt()
    arcs=t.stack((pts[None,:,0]-width,pts[None,:,0]+width),-1)
    matrix=vals.cpu().numpy();ranges=arcs.cpu().numpy();use=on.cpu().numpy()
    dev.check()
    for i,d in enumerate(data.values()):
        for j,name in enumerate(['base_support','test_support']):
            a=matrix[i,j];l=int(np.argmin(a));ids=np.flatnonzero(a<=r).tolist()
            near=[row for idx in ids for row in source[idx]]
            d[name]=dict(distance=float(a[l]),nearest=l,inside=ids,train_rows=len(near),
                families=sorted({p[0] for p in near}),decisions=sorted({p[1] for p in near}),supported=bool(ids))
        d['common_families']=sorted(set(d['base_support']['families'])&set(d['test_support']['families']))
        lo,hi=sorted((d['original'][0],d['candidate'][0]))
        d['uncovered']=union(lo,hi,ranges[i,use[i]].tolist())
    return radius
def summary(data):
    grouped=defaultdict(list)
    for k,d in data.items():
        for name in ['all',k[-1],k[-3],k[-3]+k[-1],k.split('-')[1]]:grouped[name].append(d)
    z={}
    for k,ds in grouped.items():
        a=[v for d in ds for v in d['alternatives']]
        z[k]=dict(n=len(ds),old_out=sum(not d['base_support']['supported'] for d in ds),
           out=sum(not d['test_support']['supported'] for d in ds),no_change=sum(d['change']==0 for d in ds),
           extra_prefixes=len(a),with_alt=sum(bool(d['alternatives']) for d in ds),exact=sum(v['candidate'] for v in a),
           drive_only=sum(v['same_drive'] and not v['same_turn'] for v in a),
           turn_only=sum(v['same_turn'] and not v['same_drive'] for v in a),
           at_k6=sum(6 in d['test_support']['decisions'] for d in ds),shared=sum(bool(d['common_families']) for d in ds),
           disconnected=sum(d['uncovered'][0]>0 for d in ds),
           hole_inside=sum(d['uncovered'][0]>0 and d['base_support']['supported'] and d['test_support']['supported'] for d in ds),
           max_hole=max(d['uncovered'][2] for d in ds),max_total=max(d['uncovered'][1] for d in ds),
           worst=max(d['test_support']['distance'] for d in ds),best=min(d['test_support']['distance'] for d in ds),
           old_worst=max(d['base_support']['distance'] for d in ds),delta=[min(d['change'] for d in ds),max(d['change'] for d in ds)])
    v=z['all']
    return z,dict(distance_pass=(v['out']==v['old_out']==0),all_changed=v['no_change']==0,all_novel=v['exact']==0)
def main(g,stack):
    reg=x.read(REG);retired(reg);verify(reg['pins'],g);assert set(O.iterdir())=={REG}
    assert reg['radius']==.0618029965255788
    from t1093_gpu import smi
    from t1098_fit import Device
    for f in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        fd=stack.enter_context(f.open('rb'));fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=memory.free'))>=3072 and int(smi('gpu=temperature.gpu'))<80
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    n=synthetic();rows,meta=inputs(reg,g)
    x.write(O/'FROZEN.json',dict(rows=rows,**meta,**x.identity(),**BASE))
    c,source=background(g);assert c['d_max']==reg['radius']
    dev=Device(g);assert dev.gpu
    stack.enter_context(dev.t.inference_mode());dev.check()
    radius=score(dev,rows,c,source);dev.check()
    profiles,gates=summary(rows)
    x.write(O/'CASES.json',rows)
    x.write(O/'RESULT.json',dict(reg=x.sha(REG),start=x.sha(O/'START.json'),frozen=x.sha(O/'FROZEN.json'),cases=x.sha(O/'CASES.json'),
        profiles=profiles,gates=gates,loo=radius,rank=644,radius=c['d_max'],synthetic=n,resources=dev.summary(),**meta,**x.identity(),**BASE))
    print('main',gates,profiles['all'],x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)

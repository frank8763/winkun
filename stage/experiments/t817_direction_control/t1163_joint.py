"""GPU double geometry with independent whole-subset ranking bounds."""
import hashlib
import json
import math
from collections import defaultdict
from t1162_control import R,load,start,finish,health,isolation

def best(q,g,free):
    # An increasing permutation is feasible iff it respects every fixed-score edge.
    before=[sum(1<<j for j in range(9) if not free[i] and not free[j] and q[j]<q[i]) for i in range(9)]
    higher=[sum(1<<j for j in range(9) if g[j]>g[i]) for i in range(9)]
    cost=[999]*512
    cost[0]=0
    for mask in range(511):
        if cost[mask]==999:continue
        for i in range(9):
            if mask>>i&1 or before[i]&~mask:continue
            nxt=mask|(1<<i)
            cost[nxt]=min(cost[nxt],cost[mask]+(mask&higher[i]).bit_count())
    assert cost[-1]<=36
    return [sum(free),cost[-1]]

def geometry(t,cloud,dev,sup):
    radius=sup['d_max']
    assert radius==0.0618029965255788
    def tensor(a):return t.tensor(a,device='cuda:0',dtype=t.float64)
    def near(a,b):
        return t.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist').amin(1)
    def centers(n,lo,w):
        return (t.arange(n,dtype=t.float64,device='cuda')+.5)*(w/n)+lo
    def mesh(nx,ny):
        return t.cartesian_prod(centers(nx,.08,.68),centers(ny,-.96,1.92))
    allacts=sorted(set().union(*cloud.values()))
    assert list(map(list,allacts))==sup['train_actions']
    data=tensor(allacts)
    same={k:tensor(sorted(v)) for k,v in cloud.items()}
    area={}
    lattice=mesh(256,512)
    half=math.sqrt((.68/256)**2+(1.92/512)**2)*.5
    for tag,ref in [('all',data),('k5',same[5])]:
        labels=[]
        for pos,batch in enumerate(lattice.split(4096)):
            if pos%16==0:health()
            distance=near(batch,ref)
            labels.append((distance+half<=radius-1e-12).byte()+2*(distance-half>radius+1e-12).byte())
        raw=t.cat(labels).cpu().numpy().tobytes()
        gap=raw.count(2)
        area[tag]=[raw.count(1),gap,raw.count(0),hashlib.sha256(raw).hexdigest(),
                   math.ceil(gap/131072*.68*1.92/(math.pi*radius**2))]
    slack=radius-.5*math.sqrt((.68/8)**2+(1.92/22)**2)
    coarse=int((near(mesh(8,22),same[5])<=slack).sum().item())
    assert slack>0
    a=tensor([v['action_normalized'] for v in dev])
    q=tensor([v['query'] for v in dev])
    every=near(a,data)
    query=near(q,data)
    times=t.tensor([v['decision_index'] for v in dev],device='cuda')
    stage=t.full_like(every,-1)
    for k,values in same.items():
        ids=times==k
        stage[ids]=near(a[ids],values)
    combined=t.stack((every,query,stage),1).tolist()
    flags={}
    for j,v in enumerate(dev):
        m,n,p=combined[j]
        flags[v['row_hash']]=[m<=radius,n<=radius,p<=radius if p>=0 else None,None,None,None]
    return area,[slack,coarse],flags

def run():
    out=start('MAIN')
    import torch as t
    import numpy as np
    root=R/'t1098_readout'
    parts=load(R/'t1097_returns/split_manifest.json')
    cloud=defaultdict(set)
    dev=[]
    def key(value):
        return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
                              separators=(',',':'),allow_nan=False).encode()).hexdigest()
    nt=full=0
    seen=set()
    for n,b in enumerate((root/'preflight/manifest.jsonl').open('rb'),1):
        if n%512==0:isolation.require_available()
        if b'"split":"TRAIN"' not in b and b'"split":"DEVELOPMENT"' not in b:continue
        z=json.loads(b)
        h=z.pop('row_hash')
        assert h==key(z) and h not in seen
        assert z['action_hash']==key(z['action_normalized']) and z['label_hash']==key(z['label'])
        seen.add(h)
        z['row_hash']=h
        fam=z['layout_family_id']
        j=int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100
        assert fam in parts[z['split']] and z['eligible_regression']==z['label']['full']
        if z['split']=='TRAIN':
            assert j<60
            nt+=1
            if z['eligible_regression']:
                full+=1
                cloud[z['decision_index']].add(tuple(z['action_normalized']))
        else:
            assert z['split']=='DEVELOPMENT' and 75<=j<85
            dev.append(z)
    assert (n,nt,full,len(dev))==(4437,2214,709,837)
    sup=load(root/'preflight/support_contract.json')
    with t.inference_mode():
        area,coarse,flags=geometry(t,cloud,dev,sup)
    safety=health()
    mask=load(R/'t1148_rank/MASKS.json')
    for h,m in flags.items():
        assert m[0]==mask[h][0]
        if len(mask[h])==3:assert mask[h][1]==m[2]
    pred=load(root/'score/PREDICTIONS.json')
    risk=load(root/'score/RESULT.json')['risk']
    rows={v['row_hash']:v for v in dev if v['label']['y'] is not None}
    assert set(rows)==set(pred['riskkeys']) and len(rows)==595
    facts=[rows[h] for h in pred['riskkeys']]
    mu,sd,prob,baseline=[np.asarray(col) for col in pred['risk']]
    assert all(np.isfinite(v).all() for v in (mu,sd,prob,baseline))
    truth=np.array([{'front':1,'rear':2,None:0}[z['label']['cause']] for z in facts])
    detected=np.where(1-prob[:,0]>=.5,1+prob[:,1:].argmax(1),0)
    eligible=np.array([v['label']['full'] for v in facts])
    rear={}
    for suffix,subset in [('full',eligible),('short',~eligible)]:
        rear[suffix]=int(((truth==2)&subset).sum())
        rear[suffix+'_detected']=int(((truth==2)&subset&(detected==2)).sum())
    misses={}
    for j,z in enumerate(facts):
        flags[z['row_hash']][3]=int(detected[j])
        if truth[j]==2 and detected[j]!=2:
            misses[z['episode_id']]=[z['decision_index'],z['label']['hit_step'],z['label']['full']]
    complete=[v for v in facts if v['label']['full']]
    real=np.array([[v['label']['front_mm'],v['label']['rear_mm']] for v in complete])
    assert len(real)==262
    covered=(mu[eligible]-sd[eligible]*risk['q95'])<=real
    families={}
    for row,ok in zip(complete,covered,strict=True):
        flags[row['row_hash']][4:]=ok.tolist()
        grp=families.setdefault(row['layout_family_id'],[0,0])
        grp[0]+=int(ok.all())
        grp[1]+=1
    assert families==risk['families']
    family_id=np.array([v['layout_family_id'] for v in complete])
    roles={f:(~covered[family_id==f]).sum(axis=0).tolist() for f in families}
    error=np.square(real[:,1]-mu[eligible,1])
    direct=np.square(real[:,1]-baseline[eligible,1])
    sse={'all':[len(real),float(error.sum())],'direct':[len(real),float(direct.sum())]}
    floors={}
    when=np.array([v['decision_index'] for v in complete])
    for key,take in [('rear_contact',truth[eligible]==2),('rear_under_50',real[:,1]<50),
                     ('k5',when==5),('k6',when==6)]:
        sse[key]=[int(take.sum()),float(error[take].sum())]
        floors[key]=float(np.sqrt(error[~take].sum()/262))
    frozen=load(R/'t1099_value_r2/dev.json')
    entry={z['episode_id']:z for z in dev if z['decision_index']==5}
    assert set(entry)=={z['id'] for z in frozen} and len(frozen)==len(entry)==243
    groups=defaultdict(dict)
    links={}
    for z in frozen:
        ep=z['id']
        d=entry[ep]
        assert abs(z['truth']-d['label']['rtg'])<=1e-8
        assert d['label']['end']==z['end']
        m=mask[d['row_hash']]
        if ep in misses:links[ep]=m
        groups[d['start_id']][d['branch']]=(z['pred']['split'],z['truth'],ep in misses,not m[0],not m[2])
    wrong={}
    costs={}
    margins=[]
    for name,gp in groups.items():
        q,y,mis,bad,broken=zip(*(gp[i] for i in range(9)))
        assert len({entry[name+'-B'+str(i)]['observation_hash'] for i in range(9)})==1
        codes=[]
        for i in range(9):
            for j in range(i+1,9):
                dx=q[i]-q[j]
                dy=y[i]-y[j]
                assert abs(dx)>1e-10 and abs(dy)>1e-10
                codes.append('1' if dx*dy<0 else '0')
                if dx*dy<0:margins.append(abs(dx))
        wrong[name]=''.join(codes)
        costs[name]=[best(q,y,free) for free in [mis,[mis[i] or bad[i] for i in range(9)],
                     [mis[i] or broken[i] for i in range(9)],[any(mis) or broken[i] for i in range(9)]]]
    assert len(margins)==88
    for v in dev:flags[v['row_hash']].append(v['decision_index'])
    finish(out,'MAIN','JOINT_DIAGNOSTIC_COMPLETE',counts=[nt,len(dev),len(facts),len(groups)],
           findings=dict(area=area,tile=coarse,rows=flags,sse=sse,floors=floors,misses=misses,
               rear=rear,family=families,role_fail=roles,links=links,wrong=wrong,cost=costs,
               necessary=float(np.partition(margins,39)[39]*.5)),
           gpu=dict(peak_bytes=t.cuda.max_memory_allocated(),after=safety))
if __name__=='__main__':run()

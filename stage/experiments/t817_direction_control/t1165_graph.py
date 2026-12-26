"""Frozen TRAIN, one distance matrix and closed-disk components. No paths or controller."""
import json,hashlib,math
from collections import Counter,defaultdict
from t1162_control import R,start,finish,load,health,isolation

def fingerprint(keys):return hashlib.sha256(b'|'.join(s.encode() for s in sorted(keys))).hexdigest()
def mistakes(truth):
    c=Counter(truth)
    by=Counter()
    best=0
    for (who,step),freq in c.items():
        by[who]+=freq
        best=max(best,freq+(c[who,step+1] if who else 0))
    n=len(truth)
    return [n-max(by.values()),n-max(c.values()),n-best]

def components(adj,ok):
    universe={i for i,v in enumerate(ok) if v}
    sets=[]
    while universe:
        v=universe.pop()
        group={v}
        front={v}
        while front:
            reach=set.union(*(adj[i] for i in front))
            front=universe&reach
            universe.difference_update(front)
            group.update(front)
        sets.append(sorted(group))
    return sets

def fixtures():
    for dots,cut,n in [([0,2],[True,True],1),([0,3],[True,True],2),([0,2,4],[True]*3,1),
                       ([0,2,4],[True,False,True],2)]:
        adj=[{i for i,y in enumerate(dots) if abs(x-y)<=2} for x in dots]
        assert len(components(adj,cut))==n
    for labels,ans in [([(1,1),(1,2)],[0,1,0]),([(1,1),(1,3)],[0,1,1]),
               ([(1,70),(2,70)],[1,1,1]),([(2,300),(0,0)],[1,1,1])]:
        assert mistakes(labels)==ans

def collect():
    def h(z):
        return hashlib.sha256(json.dumps(z,allow_nan=False,sort_keys=True,ensure_ascii=False,
                                         separators=(',',':')).encode()).hexdigest()
    five={}
    six={}
    seen=set()
    train=sorted(load(R/'t1097_returns/split_manifest.json')['TRAIN'])
    for n,b in enumerate((R/'t1098_readout/preflight/manifest.jsonl').open('rb'),1):
        if n%600==0:isolation.require_available()
        if b'"split":"TRAIN"' not in b:continue
        z=json.loads(b)
        key=z.pop('row_hash')
        assert key==h(z) and key not in seen and z['layout_family_id'] in train and z['split']=='TRAIN'
        assert z['action_hash']==h(z['action_normalized']) and z['label_hash']==h(z['label'])
        seen.add(key)
        if z['decision_index']==5:five[z['episode_id']]=z
        if z['decision_index']==6:six[z['episode_id']]=z
    assert n==4437 and len(seen)==2214 and len(five)==648 and five.keys()==six.keys()
    return five,six,train

def aliases(five,six,crit):
    columns={s:defaultdict(list) for s in ['Y','YV','YP','YA','H','HA']}
    events={}
    maxprev=0.
    for name,v in six.items():
        x=v['feature']
        assert len(x)==28 and all(math.isfinite(w) for w in x)
        a=tuple(v['action_normalized'])
        prev=tuple(x[26:28])
        maxprev=max(maxprev,*[abs(i-j) for i,j in zip(prev,five[name]['action_normalized'],strict=True)])
        obs=(v['observation_hash'],)
        y=x[11],x[13]
        cols=[y,y+(*x[18:20],x[20]*2),y+prev,y+a,obs,obs+a]
        for table,c in zip(columns.values(),cols,strict=True):table[c].append(name)
        z=v['label']
        if z['cause'] is None:
            assert z['full'] and z['y']==0 and z['hit_step'] is None
            events[name]=(0,0)
        else:
            assert z['y']==1 and z['hit_step']==z['end_step']-600 and 1<=z['hit_step']<=300
            events[name]=({'rear':2,'front':1}[z['cause']],z['hit_step'])
    assert maxprev<=3e-7
    report={}
    for name,groups in columns.items():
        report[name]={}
        for values in groups.values():
            ids=sorted(values)
            labels=[events[k] for k in ids]
            low=mistakes(labels)
            outcomes=[[k,*events[k]] for k in ids] if len(set(labels))>1 or any(k in crit for k in ids) else []
            spread=None
            if name.startswith('Y'):
                numbers=sorted(six[k]['label']['rtg'] for k in ids)
                spread=numbers[-1]-numbers[0]
            report[name][fingerprint(ids)]=[len(ids),low,spread,outcomes]
    return report,maxprev,fingerprint([f'{name}#{v[0]}#{v[1]}' for name,v in events.items()])

def run():
    out=start('MAIN')
    fixtures()
    import torch as t
    five,six,train=collect()
    old=load(R/'t1164_train_transfer/MAIN.json')['findings']
    tail=sorted(k.split(':')[0] for k,v in old['history'].items() if v['tail'] is not None)
    assert len(tail)==5
    groups,error,labels=aliases(five,six,tail)
    health()
    r=load(out/'REGISTRATION.json')['source']['radius']
    names=sorted(k for k,z in five.items() if z['eligible_regression'])
    owners=[five[z]['layout_family_id'] for z in names]
    assert len(names)==360
    pts={}
    for fam in train:
        for j in range(1,5):
            a,b=[five[fam+'-V'+str(i)+'-B'+str(j)]['action_normalized'] for i in (0,1)]
            assert a==b
            pts[fam+str(j)]=a
    def vec(m):return t.tensor(m,device='cuda',dtype=t.float64)
    def dist(a,b):return t.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist')
    ref=vec([five[k]['action_normalized'] for k in names])
    center=dist(ref,ref)
    edges=(center<=2*r).cpu().numpy()
    adj=[set(z.nonzero()[0].tolist()) for z in edges]
    membership=(dist(vec(list(pts.values())),ref)<=r).cpu().numpy()
    where={k:row.nonzero()[0].tolist() for k,row in zip(pts,membership,strict=True)}
    assert len(where)==128
    graph={}
    output={k:[v[0][0]*v[0][1]] for k,v in old['pairs'].items()}
    for m,exclude in enumerate(['all']+train):
        if m%8==0:health()
        ok=[s!=exclude for s in owners]
        sets=components(adj,ok)
        values={}
        membership_of={}
        active=t.tensor(ok,dtype=t.bool,device='cuda')
        for group in sets:
            key=fingerprint([names[i] for i in group])
            for i in group:membership_of[i]=key
            mask=active.clone()
            mask[group]=False
            gap=float(center[group][:,mask].amin().item())-2*r if len(sets)>1 else None
            assert gap is None or gap>0
            values[key]=[len(group),gap]
        assert sum(v[0] for v in values.values())==ok.count(True)
        graph[exclude]=values
        for label,d in old['pairs'].items():
            fam,arms=label.split(':')
            if m and fam!=exclude:continue
            hits=[]
            for j in arms:
                found=[membership_of[i] for i in where[fam+j] if ok[i]]
                assert not found or all(u==found[0] for u in found)
                hits.append(found[0] if found else None)
            original=d[2 if m else 1]
            assert [bool(h) for h in hits]==original[:2]
            assert not original[2] or (hits[0]==hits[1] and hits[0])
            output[label].append([hits,original[2]])
    assert len(output)==192 and all(len(c)==3 for c in output.values())
    finish(out,'MAIN','CONNECTIVITY_COMPLETE',fixtures=8,peak_bytes=t.cuda.max_memory_allocated(),
           findings=dict(groups=groups,max_previous_error=error,outcomes=labels,components=graph,pairs=output,tail=tail))
if __name__=='__main__':run()

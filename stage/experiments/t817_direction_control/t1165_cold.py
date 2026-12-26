"""Independent CPU audit. Exact equality partitions, feasible alarm sets and DSU cuts."""
from math import sqrt
from itertools import combinations,groupby
from collections import defaultdict,Counter
from hashlib import sha256
import json
from t1162_control import R,load,start,finish,isolation
RAD=.0618029965255788

def ident(seq):return sha256('|'.join(sorted(seq)).encode('ascii')).hexdigest()
def error(labels):
    sets=[]
    for role,k in labels:
        ok={(role,k)}
        if k>1:ok.add((role,k-1))
        sets.append(ok)
    n=len(labels)
    return [n-max(Counter(r for r,k in labels).values()),n-max(Counter(labels).values()),
            n-max(sum(x in a for a in sets) for x in set.union(*sets))]

def square(p,q):
    x=p[0]-q[0]
    y=p[1]-q[1]
    return x*x+y*y

def dsu(nodes,squared,d):
    root=dict.fromkeys(nodes)
    for i in nodes:root[i]=i
    def head(i):
        while root[i]!=i:
            root[i]=root[root[i]]
            i=root[i]
        return i
    for i,j in combinations(nodes,2):
        if squared[i][j]<=d*d:
            root[head(i)]=head(j)
    c=defaultdict(set)
    for i in nodes:c[head(i)].add(i)
    return list(c.values())

def examples():
    t=[[float((i-j)**2) for i in range(4)] for j in range(4)]
    for subset,rad,n in [([0,2],1.,1),([0,3],1.,2),([0,1,2,3],.5,1),([0,2,3],.5,2)]:
        assert len(dsu(subset,t,2*rad))==n
    for labels,expected in [([(2,299),(2,300)],[0,1,0]),([(2,298),(2,300)],[0,1,1]),
             ([(1,100),(2,100)],[1,1,1]),([(0,0),(1,1)],[1,1,1])]:
        assert error(labels)==expected

def analyze(rows,previous,critical):
    vec={}
    risk={}
    scores={}
    check=0.
    for name,h in rows.items():
        x=h['feature']
        a=h['action_normalized']
        assert len(x)==28 and h['feature_version']=='six-scan-chord-v1'
        s=previous[name]['action_normalized']
        check=max(check,abs(x[-2]-s[0]),abs(x[-1]-s[1]))
        label=h['label']
        k=label['hit_step']
        u=label['cause']
        assert (k is None and label['y']==0 and label['full']) or (u in ('front','rear') and 1<=k<=300)
        role={None:0,'front':1,'rear':2}[u]
        risk[name]=(role,k or 0)
        scores[name]=label['rtg']
        y=(x[11],x[13])
        hh=(h['observation_hash'],)
        vec[name]=[y,y+(x[18],x[19],2*x[20]),y+tuple(x[-2:]),y+tuple(a),hh,hh+tuple(a)]
    assert check<=3e-7
    groups={}
    for idx,tag in enumerate(['Y','YV','YP','YA','H','HA']):
        basis=lambda k:vec[k][idx]
        all_groups={}
        for _,grp in groupby(sorted(rows,key=basis),key=basis):
            s=sorted(grp)
            y=[risk[k] for k in s]
            count=error(y)
            report=count[1]>0 or bool(critical.intersection(s))
            span=(max(scores[k] for k in s)-min(scores[k] for k in s)) if idx<4 else None
            all_groups[ident(s)]=[len(s),count,span,[[k,*risk[k]] for k in s] if report else []]
        groups[tag]=all_groups
    return groups,check,ident([k+'#'+str(u)+'#'+str(t) for k,(u,t) in risk.items()])

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    examples()
    ref=load(R/'t1164_train_transfer/INDEPENDENT.json')['findings']
    crit={s[:-2] for s,v in ref['history'].items() if v['tail'] is not None}
    assert len(crit)==5
    train=set(load(R/'t1097_returns/split_manifest.json')['TRAIN'])
    data={5:{},6:{}}
    seen=set()
    with (R/'t1098_readout/preflight/manifest.jsonl').open('rb') as f:
        for n,line in enumerate(f,1):
            if b'"split":"TRAIN"' not in line:continue
            row=json.loads(line)
            assert row['split']=='TRAIN' and row['layout_family_id'] in train
            assert row['row_hash'] not in seen
            seen.add(row['row_hash'])
            k=row['decision_index']
            if k in data:data[k][row['episode_id']]=row
    assert n==4437 and len(seen)==2214 and len(data[5])==648 and data[5].keys()==data[6].keys()
    aliases,delta,digest=analyze(data[6],data[5],crit)
    disk={s:z['action_normalized'] for s,z in data[5].items() if z['label']['full']}
    ids=sorted(disk)
    assert len(ids)==360
    distances=[[square(disk[i],disk[j]) for j in ids] for i in ids]
    points={}
    for fam in sorted(train):
        for i in '1234':
            act=data[5][fam+'-V0-B'+i]['action_normalized']
            assert data[5][fam+'-V1-B'+i]['action_normalized']==act
            points[fam+i]={j for j,key in enumerate(ids) if square(act,disk[key])<=RAD**2}
    assert len(points)==128
    graph={}
    cases={}
    for step,exclude in enumerate(['all']+sorted(train)):
        if not step%5:isolation.require_available()
        keep=[i for i,s in enumerate(ids) if s.split('-V')[0]!=exclude]
        subsets=dsu(keep,distances,2*RAD)
        comps={}
        cuts={}
        for subset in subsets:
            key=ident([ids[i] for i in subset])
            for i in subset:comps[i]=key
            other=set(keep)-subset
            gap=sqrt(min(distances[i][j] for i in subset for j in other))-2*RAD if other else None
            assert gap is None or gap>0
            cuts[key]=[len(subset),gap]
        graph[exclude]=cuts
        for name,pair in ref['pairs'].items():
            fam,name2=name.split(':')
            if exclude not in ('all',fam):continue
            found=[]
            for letter in name2:
                hits={comps[x] for x in points[fam+letter] if x in comps}
                assert len(hits)<=1
                found.append(next(iter(hits),None))
            base=pair[1 if exclude=='all' else 2]
            assert [x is not None for x in found]==base[:2]
            assert not base[2] or (found[0] is not None and found[0]==found[1])
            cases.setdefault(name,[pair[0][0]*pair[0][1]]) .append([found,base[2]])
    assert len(cases)==192 and all(len(v)==3 for v in cases.values())
    finish(out,'INDEPENDENT','COLD_COMPLETE',read_main=False,fixtures=8,findings=dict(groups=aliases,
           max_previous_error=delta,outcomes=digest,components=graph,pairs=cases,tail=sorted(crit)))
if __name__=='__main__':run()

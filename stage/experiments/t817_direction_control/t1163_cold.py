"""CPU first. Independent disk scans, record joins, error accounting and ordered merge."""
from bisect import bisect_left,bisect_right
from itertools import combinations
from collections import defaultdict
from hashlib import sha256
from math import fsum,sqrt,dist,hypot,pi,ceil
import json
from t1162_control import R,load,start,finish,isolation

def disk_slices(cloud,r):
    # For a given drive coordinate, intersect every closed disk with that line.
    h=hypot(.34/256,.96/512)
    axis=[(2*j-511)*.96/512 for j in range(512)]
    result=bytearray()
    for i in range(256):
        if not i%64:isolation.require_available()
        d=.08+(2*i+1)*.34/256
        line=bytearray([2])*512
        for radius,flag in [(r+h+1e-12,0),(r-h-1e-12,1)]:
            for x,y in cloud:
                if abs(x-d)>radius:continue
                span=sqrt(max(0,radius**2-(d-x)**2))
                lo=bisect_left(axis,y-span)
                hi=bisect_right(axis,y+span)
                line[lo:hi]=bytes([flag])*(hi-lo)
        result.extend(line)
    blank=result.count(2)
    return [result.count(1),blank,result.count(0),sha256(result).hexdigest(),
            ceil(.68*1.92*blank/(len(result)*pi*r*r))]

def merge_cost(scores,values,free):
    fixed=sorted([i for i in range(9) if i not in free],key=scores.__getitem__)
    move=sorted(free,key=values.__getitem__)
    # Append the higher of two sorted tails last, count inversions with earlier items.
    tab={}
    for a in range(len(fixed)+1):
        for b in range(len(move)+1):
            if a==b==0:
                tab[0,0]=0
                continue
            before=fixed[:a]+move[:b]
            def cost(j):return sum(values[k]>values[j] for k in before)
            tab[a,b]=min(tab[a-1,b]+cost(fixed[a-1]) if a else 999,
                         tab[a,b-1]+cost(move[b-1]) if b else 999)
    return tab[len(fixed),len(move)]

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    root=R/'t1098_readout'
    r=load(root/'preflight/support_contract.json')['d_max']
    assert r==0.0618029965255788
    split=load(R/'t1097_returns/split_manifest.json')
    train=defaultdict(set)
    dev={}
    complete=0
    nt=0
    with (root/'preflight/manifest.jsonl').open('rb') as f:
        for n,raw in enumerate(f,1):
            if b'"split":"CALIBRATION"' in raw:continue
            assert b'"split":"TRAIN"' in raw or b'"split":"DEVELOPMENT"' in raw
            row=json.loads(raw)
            k=row['decision_index']
            assert row['layout_family_id'] in split[row['split']]
            if row['split']=='TRAIN':
                nt+=1
                if row['label']['full']:
                    train[k].add(tuple(row['action_normalized']))
                    complete+=1
            else:
                assert row['row_hash'] not in dev
                dev[row['row_hash']]=row
    assert (n,nt,complete,len(dev))==(4437,2214,709,837)
    all_actions=set.union(*train.values())
    assert len(all_actions)==677 and len(train[5])==328
    box={k:disk_slices(cloud,r) for k,cloud in [('all',all_actions),('k5',train[5])]}
    slack=r-hypot(.68/16,1.92/44)
    grid=sum(min(dist((.08+(i+.5)*.085,-.96+(j+.5)*1.92/22),p) for p in train[5])<=slack
             for i in range(8) for j in range(22))
    frozen=load(R/'t1148_rank/MASKS.json')
    status={}
    starts=defaultdict(dict)
    for idx,(h,row) in enumerate(dev.items()):
        if idx%200==0:isolation.require_available()
        action=row['action_normalized']
        same=train.get(row['decision_index'])
        local=any(dist(action,p)<=r for p in same) if same else None
        ok=min(dist(action,p) for p in all_actions)<=r
        query=min(dist(row['query'],p) for p in all_actions)<=r
        assert frozen[h][0]==ok
        if row['decision_index']==5:
            assert frozen[h][1]==local
            starts[row['start_id']][row['branch']]=row
        status[h]=[ok,query,local,None,None,None]
    pred=load(root/'score/PREDICTIONS.json')
    quant=load(root/'score/RESULT.json')['risk']['q95']
    known=pred['riskkeys']
    assert len(set(known))==len(known)==595
    sse=defaultdict(list)
    misses={}
    rear_hits=defaultdict(int)
    by_family=defaultdict(list)
    roles=defaultdict(lambda:[0,0])
    groups=['all','rear_contact','rear_under_50','k5','k6']
    for h,mu,sd,probs,base in zip(known,*pred['risk'],strict=True):
        row=dev[h]
        label=row['label']
        full=label['full']
        actual=label['cause']
        assert label['y'] is not None
        guess=0 if 1-probs[0]<.5 else (2 if probs[2]>probs[1] else 1)
        status[h][3]=guess
        k=row['decision_index']
        if actual=='rear':
            suffix='full' if full else 'short'
            rear_hits[suffix]+=1
            rear_hits[suffix+'_detected']+=int(guess==2)
            if guess!=2:
                assert row['episode_id'] not in misses
                misses[row['episode_id']]=[k,label['hit_step'],full]
        if not full:continue
        assert k in (5,6)
        values=[label['front_mm'],label['rear_mm']]
        status[h][4:]=[val>=m-quant*scale for val,m,scale in zip(values,mu,sd,strict=True)]
        group=row['layout_family_id']
        by_family[group].append(all(status[h][4:]))
        for j in range(2):roles[group][j]+=int(not status[h][4+j])
        err=(values[1]-mu[1])**2
        sse['all'].append(err)
        sse['direct'].append((values[1]-base[1])**2)
        sse['k'+str(k)].append(err)
        if actual=='rear':sse['rear_contact'].append(err)
        if values[1]<50:sse['rear_under_50'].append(err)
    assert len(sse['all'])==262
    sums={z:[len(sse[z]),fsum(sse[z])] for z in groups+['direct']}
    floors={z:sqrt(max(0,fsum(sse['all'])-fsum(sse[z]))/262) for z in groups[1:]}
    families={g:[sum(v),len(v)] for g,v in by_family.items()}
    q=load(R/'t1099_value_r2/dev.json')
    lookup={o['id']:o for o in q}
    assert len(lookup)==len(q)==243
    pair_flags={}
    curves={}
    links={}
    gaps=[]
    for name,d in starts.items():
        assert len(d)==9 and len({x['observation_hash'] for x in d.values()})==1
        values=[d[i]['label']['rtg'] for i in range(9)]
        scores=[lookup[d[i]['episode_id']]['pred']['split'] for i in range(9)]
        assert all(abs(values[j]-lookup[d[j]['episode_id']]['truth'])<=1e-8 for j in d)
        m=set()
        outside=set()
        breaks=set()
        for j,t in d.items():
            a,b,c=frozen[t['row_hash']]
            if not a:outside.add(j)
            if not c:breaks.add(j)
            if t['episode_id'] in misses:
                m.add(j)
                links[t['episode_id']]=[a,b,c]
        free=[m,m|outside,m|breaks,set(range(9)) if m else breaks]
        curves[name]=[[len(s),merge_cost(scores,values,s)] for s in free]
        marks=''
        for i,j in combinations(range(9),2):
            assert abs(values[j]-values[i])>1e-10 and abs(scores[i]-scores[j])>1e-10
            wrong=(scores[i]<scores[j])!=(values[i]<values[j])
            marks+=str(int(wrong))
            if wrong:gaps.append(abs(scores[j]-scores[i])/2)
        pair_flags[name]=marks
    assert len(gaps)==88 and links.keys()==misses.keys()
    for h,v in dev.items():status[h].append(v['decision_index'])
    finish(out,'INDEPENDENT','COLD_COMPLETE',counts=[nt,len(dev),len(known),len(starts)],
           findings=dict(area=box,tile=[slack,grid],rows=status,sse=sums,floors=floors,misses=misses,
               rear=dict(rear_hits),family=families,role_fail=dict(roles),links=links,wrong=pair_flags,cost=curves,
               necessary=max(sorted(gaps)[:40])),read_main=False)
if __name__=='__main__':run()

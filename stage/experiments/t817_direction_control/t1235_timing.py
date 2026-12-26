"""T1235. Read only archived TRAIN responses after rechecking both forecast seals."""
from t1178_control import *
import math, gzip, itertools, statistics
from collections import Counter,defaultdict
import numpy as np
from t1165_compare import match
B=R/'t1234_train_two_windows'
A=R/'t1234a_same_history'
DOC=D/'T1235_ACTION_TIMING.md'
PRE='deb3683013b385fc332f2739a45ac84d0a0b9a475a679d5080b1d23851e8381b'
TERMS='progress heading_motion distance step success collision proximity smoothness near_goal_speed stalled'.split()
FIELDS='left right ctrl xy xy1 gap1 breach at_breach dC common_dC dG common_dG suffix_dG collision progress heading other dt'.split()
def ledger(f):return {s[66:]:s[:64] for s in f.read_text().splitlines() if s}
def freeze():
    pins={};retired=set()
    for d,tag in [(A,'0be4cdb72d8131c018a9599153257f856a1746e88f6955268aafc1fc6fa3c2d0'),(B,'bd70393aa573b191d59ab88936c1058b9b0e1e166129a67b7471039140e02895')]:
        assert sha(d/'RECEIPT.sha256')==tag
        rc=ledger(d/'RECEIPT.sha256');verify(rc)
        pins[rel(d/'RECEIPT.sha256')]=tag;pins.update(rc)
        raw=ledger(d/'SHA256.txt')
        for s,h in raw.items():
            if (ROOT/s).parent in (A,B) or s.endswith('/ticks.jsonl.gz'):
                assert pins.setdefault(s,h)==h
        verify(pins)
        retired.update(map(tuple,load(d/'REGISTRATION.json')['retired']))
        for f in [d/'REGISTRATION.json',d/'CLOSEOUT.json',d/'LOCAL_READBACK.json',*d.glob('*IDENTITY.json')]:
            z=load(f);retired.add((z['pid'],z['ticks']))
    for f in [E/'t1165_compare.py',E/'t1162_control.py',E/'t1097_returns.py',E/'t1234_score.py',E/'t1234a_same_history.py',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1097_RETURNS_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',
              D/'T1194_FOUR_ARM_CLOCK_PROTOCOL.md',D/'T1234_TRAIN_TWO_WINDOWS.md',D/'T1234A_SAME_HISTORY.md']:
        pins[rel(f)]=sha(f)
    src=load(B/'REGISTRATION.json')['source'];anc=load(A/'REGISTRATION.json')['source']
    assert src['groups']==anc['groups'] and len(src['files'])==1528
    src['blocks']=anc['blocks']
    raw={k:rel((ROOT/s).with_name('ticks.jsonl.gz')) for k,s in src.pop('files').items()}
    assert set(raw.values())=={s for s in pins if s.endswith('/ticks.jsonl.gz')}
    assert len(src['folds'])==32 and all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+k).encode()).hexdigest(),16)%100<60 for k in src['folds'])
    src['raw']=raw
    return pins,retired,src
def same(x,y):
    z=dict(exact=0,numeric=0,max_error=0.)
    match(x,y,z)
    return z
def restrict(out,s):
    assert not (out/'INDEPENDENT_START.json').exists()
    pre=load(B/'SEAL.json')
    assert not pre['labels_read'] and pre['wall_ns']<load(B/'INDEPENDENT_START.json')['wall_ns']
    verify(pre['snapshot'])
    pred,hot=[load(B/(name+'.json'))['rows'] for name in ('FORECAST','MAIN_FORECAST')]
    stat=same(pred,hot)
    groups=defaultdict(list);by_start={}
    assert sorted(pred)==sorted(s['raw'])
    for k,z in pred.items():
        f=k.partition('-V')[0];start=k.rsplit('-B',1)[0];key=z['ids'][0]
        assert f in s['folds'] and by_start.setdefault(start,key)==key
        groups[key].append(k)
    assert len(by_start)==len(groups)==72
    assert all(len({k.rsplit('-B',1)[0] for k in row})==1 and sum(k.endswith('-B0') for k in row)==1 for row in groups.values())
    assert sum(math.comb(len(row),2) for row in groups.values())==17682
    for k,g in s['blocks'].items():
        assert len(g)==4 and len({pred[v]['ids'][0] for v in g})==1
    return dict(previous_forecast_hashes=pre['snapshot'],agreement=stat,groups={h:sorted(v) for h,v in groups.items()},
                new_predictions=0,raw_labels_read=False,previously_seen=True)
def check_arm(k,rec,old):
    assert rec['end']==old['step'] and rec['status']==old['end']
    assert rec['breach']==min([j for j in old['run'][4] if j] or [0])
    assert abs(rec['C']-min(old['run'][3]))<=1e-9
    assert abs(rec['G']-sum(rec['components']))<=1e-9
    assert 500<rec['end']<=900
    assert rec['breach']==0 or rec['breach']>500

def cold_arm(f,a):
    prefix=[];rows=[];vals=[];times=[];breach=0
    with gzip.open(f,'rb') as stream:
        for j,line in enumerate(stream,1):
            r=json.loads(line)
            assert r['step']==j and abs(r['time']-.002*j)<=1e-9
            z=[*r['qpos'],*r['ctrl'],*r['gap']]
            if j<=500:prefix.append(z);continue
            if j<=600:assert r['entered']==a
            assert len(r['terms'])==10 and abs(r['reward']-math.fsum(r['terms']))<1e-9
            gg=1000.*min(r['gap'])
            if not breach and gg<50:breach=j
            rows.append([*r['qpos'][:2],*r['ctrl'],gg])
            vals.append([r['reward'],*r['terms']])
            times.append(j)
    assert len(rows)==j-500
    scores=[math.fsum(part) for part in zip(*vals)]
    flag=r['flags']
    end='collision' if flag[0] else 'offroad' if flag[3] else 'arrival' if flag[1] else 'timeout' if flag[2] else 'running'
    rec=dict(end=j,status=end,breach=breach,C=min(min(z[6] for z in rows),1000*min(min(z[-2:]) for z in prefix)),G=scores[0],components=scores[1:],
             head=math.fsum(v[0] for v in vals[:100]),action=a)
    return rec,np.asarray(prefix),rows,[r[0] for r in vals]

def main_arm(f,a):
    with gzip.open(f,'rb') as stream:seq=list(map(json.loads,stream))
    n=len(seq);t=np.arange(1,n+1);later=seq[500:]
    assert np.array_equal([r['step'] for r in seq],t) and np.max(np.abs(np.array([r['time'] for r in seq])-t/500))<1e-9
    assert (np.array([r['entered'] for r in later[:100]])==a).all()
    pre=np.hstack([np.asarray([r[q] for r in seq[:500]]) for q in ['qpos','ctrl','gap']])
    v=np.asarray([r['reward'] for r in later]);terms=np.asarray([r['terms'] for r in later])
    assert np.max(abs(terms.sum(1)-v))<=1e-9
    g=np.asarray([r['gap'] for r in later]).min(1)*1000
    rows=np.column_stack((np.asarray([r['qpos'] for r in later])[:,:2],np.asarray([r['ctrl'] for r in later]),g))
    assert rows.shape==(n-500,7)
    rec=dict(end=n,status=later[-1]['status'],breach=int(np.argmax(g<50))+501 if np.any(g<50) else 0,
             C=float(min(g.min(),1000*pre[:,-2:].min())),G=float(v.sum()),components=terms.sum(0).tolist(),head=float(v[:100].sum()),action=a)
    return rec,pre,rows,v

def cold_pairs(keys,arms,tracks,rew):
    result=[]
    for i,j in itertools.combinations(range(len(keys)),2):
        a,b=arms[i],arms[j];u=tracks[i];v=tracks[j];n=min(len(u),len(v))
        t1=t2=t3=t4=breach=0;at=None
        left=right=math.inf
        for t,(x,y) in enumerate(zip(u,v),1):
            if not t1 and any(abs(x[h]-y[h])>1e-9 for h in range(2,6)):t1=t
            d=math.hypot(x[0]-y[0],x[1]-y[1])
            if not t2 and d>1e-9:t2=t
            if not t3 and d>=.001:t3=t
            if not t4 and abs(x[6]-y[6])>=1.:t4=t
            if not breach and min(x[6],y[6])<50:breach=t;at=abs(y[6]-x[6])
            left=min(left,x[6]);right=min(right,y[6])
        delta=b['G']-a['G']
        common=math.fsum(y-x for x,y in zip(rew[i],rew[j]))
        vals=[y-x for x,y in zip(a['components'],b['components'],strict=True)]
        ci,pi,hi=vals[5],vals[0],vals[1]
        result.append([keys[i],keys[j],t1,t2,t3,t4,breach,at,b['C']-a['C'],right-left,delta,common,
                math.fsum(rew[j][n:])-math.fsum(rew[i][n:]),ci,pi,hi,math.fsum(vals[2:5]+vals[6:]),b['end']-a['end']])
    return result
def gpu_pairs(keys,arms,tracks,rew):
    import torch as t
    def g(a):return t.as_tensor(a,device='cuda',dtype=t.float64)
    n=len(keys);length=g([len(v) for v in tracks]).long()
    K=int(length.max());z=np.zeros((n,K,7));w=np.zeros((n,K))
    for i,(fr,gains) in enumerate(zip(tracks,rew)):
        z[i,:len(fr)]=fr;w[i,:len(fr)]=gains
    z=g(z);w=g(w)
    i,j=t.triu_indices(n,n,1,device='cuda')
    valid=t.arange(K,device='cuda')[None,:]<t.minimum(length[i],length[j])[:,None]
    delta=z[j]-z[i]
    def first(cond):
        v=valid&cond
        return t.where(v.any(1),v.long().argmax(1)+1,0)
    xy=delta[:,:,:2].square().sum(2).sqrt()
    ctrl=first(delta[:,:,2:6].abs().amax(2)>1e-9)
    moved=first(xy>1e-9);milli=first(xy>=.001);gap=first(delta[:,:,6].abs()>=1.)
    cross=first(t.minimum(z[i,:,6],z[j,:,6])<50.)
    at=delta[:,:,6].abs().gather(1,(cross-1).clamp(min=0)[:,None]).flatten()
    def low(arm):return t.where(valid,z[arm,:,6],math.inf).amin(1)
    dc=g([a['C'] for a in arms]);dg=w.sum(1)
    common=t.where(valid,w[j]-w[i],0.).sum(1)
    comp=g([a['components'] for a in arms])
    other=(comp[j]-comp[i])
    parts=[i,j,ctrl,moved,milli,gap,cross,at,dc[j]-dc[i],low(j)-low(i),dg[j]-dg[i],common,
           dg[j]-dg[i]-common,other[:,5],other[:,0],other[:,1],other.sum(1)-other[:,[5,0,1]].sum(1),length[j]-length[i]]
    return [[keys[a],keys[b],x,y,z0,m,h,k if h else None,*tail] for a,b,x,y,z0,m,h,k,*tail in zip(*[p.tolist() for p in parts],strict=True)]

def cold_group(keys,a,t):
    n=min(map(len,t));begin=0;end=0
    spread=[];at=[]
    for j in range(n):
        low=[row[j][6] for row in t]
        spread.append(max(low)-min(low))
        if not begin and min(low)<50:
            begin=j+1
            at=[min(low),max(low)]
    if all(q['breach'] for q in a):end=max(q['breach'] for q in a)-500
    c=[v['C'] for v in a];ref=next(q for k,q in zip(keys,a) if k.endswith('-B0'))
    return dict(n=len(a),Cmin=min(c),Cmax=max(c),span=max(c)-min(c),base=ref['C'],best_gain=max(c)-ref['C'],
        deficit=max(0.,50.-max(c)),common=n,first=begin,last=end,at=at,
        max_before=max(spread[:begin]) if begin else None,max_common=max(spread),max_head=max(spread[:100]),
        min_G=min(q['G'] for q in a),max_G=max(q['G'] for q in a),
        collisions=sum(q['status']=='collision' for q in a),earliest_1mm=next((j for j,v in enumerate(spread,1) if v>=1),0))
def main_group(keys,a,t):
    n=min(x['end'] for x in a)-500
    g=np.stack([row[:n,6] for row in t]);diff=np.ptp(g,axis=0)
    first=np.flatnonzero(g.min(0)<50)
    b=int(first[0])+1 if len(first) else 0
    end=[x['breach'] for x in a]
    c=np.array([v['C'] for v in a]);r=np.array([v['G'] for v in a])
    u=keys.index(keys[0].rsplit('-B',1)[0]+'-B0')
    return dict(n=len(keys),Cmin=float(c.min()),Cmax=float(c.max()),span=float(np.ptp(c)),base=float(c[u]),
        best_gain=float(c.max()-c[u]),deficit=max(0.,float(50-c.max())),common=n,first=b,last=max(end)-500 if min(end)>0 else 0,
        at=[float(g[:,b-1].min()),float(g[:,b-1].max())] if b else [],max_before=float(diff[:b].max()) if b else None,
        max_common=float(diff.max()),max_head=float(diff[:100].max()),min_G=float(r.min()),max_G=float(r.max()),
        collisions=len([1 for v in a if v['status']=='collision']),earliest_1mm=int(np.argmax(diff>=1))+1 if np.any(diff>=1) else 0)

def describe(v):
    if not v:return []
    return [len(v),float(min(v)),float(statistics.median(v)),float(max(v))]
def sign(x,eps):return int(x>eps)-int(x< -eps)
def scalar_stats(rows):
    def directions(ri,ci):
        n=[0,0,0,0]
        for r in rows:
            x=sign(r[ci],1e-9);y=sign(r[ri] if ri!=99 else r[10]-r[13],1e-10)
            n[0 if x==0 else 1 if y==0 else 2 if x*y>0 else 3]+=1
        return n
    return dict(n=len(rows),actual=directions(10,8),common=directions(11,9),no_penalty=directions(99,8),
        progress=directions(14,8),heading=directions(15,8),
        timing=[describe([r[j] for r in rows if r[j]]) for j in range(2,7)],
        absC=describe([abs(r[8]) for r in rows]),absCommonC=describe([abs(r[9]) for r in rows]),
        at=describe([r[7] for r in rows if r[6]]),different_length=sum(r[17]!=0 for r in rows),
        by_breach=[sum(bool(r[6]) and 0<r[j]<=r[6] for r in rows) for j in range(2,6)],
        at_least_1=sum(abs(r[8])>=1 for r in rows))
def main_stats(rows):
    if not rows:return dict(n=0,actual=[0]*4,common=[0]*4,no_penalty=[0]*4,progress=[0]*4,heading=[0]*4,
        timing=[[] for _ in range(5)],absC=[],absCommonC=[],at=[],different_length=0,by_breach=[0]*4,at_least_1=0)
    d=np.array([v[2:] for v in rows],dtype='f8')
    def counts(x,y):
        ct=abs(x)<=1e-9;gt=abs(y)<=1.e-10
        sel=np.where(ct,0,np.where(gt,1,np.where(np.signbit(x)==np.signbit(y),2,3)))
        return np.bincount(sel,minlength=4).tolist()
    def stats(x):
        return [len(x),float(x.min()),float(np.median(x)),float(x.max())] if len(x) else []
    c=d[:,6]
    return dict(n=len(d),actual=counts(c,d[:,8]),common=counts(d[:,7],d[:,9]),no_penalty=counts(c,d[:,8]-d[:,11]),
        progress=counts(c,d[:,12]),heading=counts(c,d[:,13]),timing=[stats(u[u>0]) for u in d[:,:5].T],
        absC=stats(abs(c)),absCommonC=stats(abs(d[:,7])),at=stats(d[d[:,4]>0,5]),
        different_length=int(np.count_nonzero(d[:,15])),
        by_breach=np.sum((d[:,:4]>0)&(d[:,:4]<=d[:,4:5]),axis=0).tolist(),at_least_1=int(np.sum(abs(c)>=1)))
def sections(rows,arms,blocks,seen):
    parts=defaultdict(list);idx={}
    for name,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            typ='steer' if (i,j) in [(0,1),(2,3)] else 'drive' if (i,j) in [(0,2),(1,3)] else 'diagonal'
            idx[tuple(sorted([ns[i],ns[j]]))]=(name,typ)
    assert len(idx)==858
    flip=[];keys=['all','steer','drive','diagonal','one_mm','same_time','different_time','no_collision','flipped',
                  'low_both','only_safe','excluded_groups','grid_switch','no_collision_unsafe','same_time_one_mm']
    for r in rows:
        l,h=r[:2];a,b=arms[l],arms[h]
        parts['all'].append(r)
        if abs(r[8])>=1:parts['one_mm'].append(r)
        parts['different_time' if r[17] else 'same_time'].append(r)
        if not r[17] and abs(r[8])>=1:parts['same_time_one_mm'].append(r)
        if a['C']>=50 and b['C']>=50:parts['only_safe'].append(r)
        if a['C']<50 and b['C']<50:parts['low_both'].append(r)
        if a['status']!=b['status']:
            assert {a['status'],b['status']}=={'collision','timeout'}
            parts['flipped'].append(r)
        if a['status']==b['status']=='timeout':
            parts['no_collision'].append(r)
            if a['C']<50 and b['C']<50:parts['no_collision_unsafe'].append(r)
        if l.rsplit('-B',1)[0] in seen:parts['excluded_groups'].append(r)
        if (l,h) in idx:
            block,typ=idx[(l,h)];parts[typ].append(r)
            if a['status']!=b['status']:
                parts['grid_switch'].append(r)
                flip.append([block,typ,*r])
    assert [len(parts[k]) for k in ['all','drive','steer','diagonal','flipped','grid_switch']]==[17682,286,286,286,138,7]
    return {q:parts[q] for q in keys},flip
def compute(out,s,ind):
    stage=load(out/'SEAL.json')
    verify(stage['previous_forecast_hashes'])
    assert stage['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
    if ind:assert not (out/'MAIN_START.json').exists()
    else:
        import torch
        torch.set_num_threads(1)
    preds=load(B/('FORECAST.json' if ind else 'MAIN_FORECAST.json'))['rows']
    truth=load(B/('INDEPENDENT.json' if ind else 'MAIN.json'))['findings']['rows']
    excluded={k.rsplit('-B',1)[0] for k,v in preds.items() if v['permit']==[True,False]}
    assert len(excluded)==4
    arms={};pairs=[];groups={};mx=0.
    for q,keys in enumerate(stage['groups'].values()):
        assert not (out/'STOP').exists()
        isolation.require_available()
        if q%12==0:health()
        positions=[];reward=[];values=[];ref=None
        for key in keys:
            f=ROOT/s['raw'][key];a=preds[key]['action']
            rec,pre,v,r=(cold_arm if ind else main_arm)(f,a)
            check_arm(key,rec,truth[key])
            if ref is None:ref=pre
            err=float(np.max(abs(pre-ref)))
            assert err<=1e-9 and np.all(np.asarray(pre)[:,-2:]>=.05)
            mx=max(mx,err)
            arms[key]=rec;positions.append(v);reward.append(r);values.append(rec)
        part=(cold_pairs if ind else gpu_pairs)(keys,values,positions,reward)
        for rec in part:
            assert len(rec)==len(FIELDS) and abs(rec[10]-rec[11]-rec[12])<=1e-9 and abs(rec[10]-sum(rec[13:17]))<=1e-9
        pairs.extend(part)
        label=keys[0].rsplit('-B',1)[0]
        groups[label]=(cold_group if ind else main_group)(keys,values,positions)
    assert len(arms)==1528 and len(groups)==72
    parts,flips=sections(pairs,arms,s['blocks'],excluded)
    blocks={k:(scalar_stats if ind else main_stats)(v) for k,v in parts.items()}
    return dict(arms=arms,groups=groups,fields=FIELDS,pairs=pairs,grid_flips=flips,summary=blocks,excluded=sorted(excluded),
                prefix_max_error=mx,raw_count=sum(v['end'] for v in arms.values()))

def fixture():
    import torch
    torch.set_num_threads(1)
    keys=['T0-B0','T0-B1','T0-B2','T0-B3']
    arms=[];track=[];rewards=[]
    for j,n in enumerate([300,301,400,400]):
        v=np.zeros((n,7));v[:,6]=55.
        v[:,2]=j;v[1:,0]=.001*j
        if j<2:
            v[99,6]=50.;v[100:,6]=49.-j;v[-1,6]=0.
        if j==3:v[:,6]=54.
        seq=np.zeros(n);seq[0]=j;seq[-1]=-12 if j<2 else 0.
        rec=dict(C=float(v[:,6].min()),G=float(seq.sum()),components=[float(j),0.,0.,0.,0.,float(seq[-1]),0.,0.,0.,0.],
            end=500+n,breach=601 if j<2 else 0,status='collision' if j<2 else 'timeout')
        track.append(v);rewards.append(seq);arms.append(rec)
    rows=cold_pairs(keys,arms,[v.tolist() for v in track],[v.tolist() for v in rewards])
    h=gpu_pairs(keys,arms,track,rewards)
    assert rows[0][2:7]==[1,2,2,101,101] and rows[0][17]==1
    assert rows[-1][6]==0 and rows[-1][7] is None and rows[-1][5]==1
    assert rows[0][10:13]==[1.,13.,-12.]
    a=cold_group(keys,arms,[v.tolist() for v in track]);b=main_group(keys,arms,track)
    assert a['first']==101 and a['last']==0 and a['common']==300
    return same([a,rows,scalar_stats(rows)],[b,h,main_stats(h)])
def report(out):
    a=load(out/'INDEPENDENT.json');b=load(out/'MAIN.json')
    assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    f=a['findings'];g=b['findings']
    stats=same(f,g)
    assert f['raw_count']==1290877
    groups=f['groups']
    summaries={}
    for tag,keys in [('all',sorted(groups)),('safe',[k for k,v in groups.items() if v['Cmin']>=50]),
        ('unsafe',[k for k,v in groups.items() if v['Cmax']<50]),('excluded',f['excluded']),
        ('flipped',[k for k,v in groups.items() if 0<v['collisions']<v['n']]),
        ('unsafe_never_hit',[k for k,v in groups.items() if v['Cmax']<50 and not v['collisions']]),
        ('all_hit',[k for k,v in groups.items() if v['collisions']==v['n']])]:
        rows=[groups[k] for k in keys]
        d={field:describe([v[field] for v in rows if v[field] is not None]) for field in
            ['base','Cmin','Cmax','best_gain','span','deficit','max_head','max_before','max_common']}
        d['n']=len(rows);d['all_breached']=sum(bool(v['last']) for v in rows)
        d['first_step']=describe([v['first'] for v in rows if v['first']])
        d['last_step']=describe([v['last'] for v in rows if v['last']])
        d['spread_first_cross_steps']=describe([v['last']-v['first'] for v in rows if v['last']])
        d['cross_by_first_action']=sum(0<v['first']<=100 for v in rows)
        d['one_mm_by_breach']=sum(0<v['earliest_1mm']<=v['first'] for v in rows)
        d['one_mm_anytime']=sum(v['earliest_1mm']>0 for v in rows)
        d['positive_best_gain']=sum(v['best_gain']>1e-9 for v in rows)
        d['over_1mm_best_gain']=sum(v['best_gain']>=1 for v in rows)
        d['over_1mm_span']=sum(v['span']>=1 for v in rows)
        summaries[tag]=d
    assert summaries['unsafe']['n']+summaries['safe']['n']==72
    return dict(group_summary=summaries,groups=groups,agreement=stats,pair_summary=f['summary'],
        grid_flips=f['grid_flips'],fields=f['fields'],raw_count=f['raw_count'],excluded_histories=f['excluded'],
        prefix_max_error=f['prefix_max_error'],training_authorized=False,previously_seen=True,new_predictions=0)
def main():
    role=os.getenv('STAGE_ROLE')
    if not role:
        dispatch=[[r,'t1235_timing.py'] for r in ('CHECK_FIXTURE','SEAL','INDEPENDENT','MAIN','RESULT')]
        return launch('T1235','t1235_action_timing',DOC,PRE,freeze,dispatch,dict(MiB=128,arms=1528,groups=72,
            steps_per_route_max=1375200,pairs=17682,previously_seen=True,no_fit=True))
    out=start(role)
    src=load(out/'REGISTRATION.json')['source']
    if role=='CHECK_FIXTURE':finish(out,role,'SYNTHETIC_ONLY',comparison=fixture())
    elif role=='SEAL':finish(out,role,'FORECASTS_VERIFIED',**restrict(out,src))
    elif role in ('INDEPENDENT','MAIN'):
        finish(out,role,'TRAIN_COUNTERFACTUAL',findings=compute(out,src,role=='INDEPENDENT'))
    elif role=='RESULT':
        finish(out,role,'MATCHED_NO_GO',**report(out))
    else:raise ValueError(role)
if __name__=='__main__':main()

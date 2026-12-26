"""Independent scalar reconstruction from archived files and original TRAIN rows."""
import math,gzip,itertools,struct,json,hashlib,re
from pathlib import Path
from collections import defaultdict,Counter
from t1136_io import x,O,REG,S,H,R,BASE,run,check,verify,retired
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(obj):
    b=json.dumps(obj,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()
def bits(a):return struct.pack('<ff',*a)
def native(a):return list(struct.unpack('<ff',bits(a)))
def same(u,v,key=''):
    if isinstance(u,dict):
        assert set(u)==set(v),key
        return max((same(val,v[k],key+'/'+k) for k,val in u.items()),default=0.)
    if isinstance(u,list):
        assert len(u)==len(v),key
        return max((same(a,b,key+'/'+str(i)) for i,(a,b) in enumerate(zip(u,v))),default=0.)
    if isinstance(u,float):
        assert math.isfinite(u) and abs(u-v)<=1e-12,(key,u,v)
        return abs(u-v)
    assert u==v,(key,u,v)
    return 0.
def uncovered(a,b,spans):
    # Sweep endpoints with multiplicities, retaining zero-length covered points.
    i,j=sorted([a,b]);events=Counter({i:0,j:0})
    for low,high in spans:
        if high<i or low>j:continue
        events[max(i,low)]+=1;events[min(j,high)]-=1
    prev=i;n=0;miss=[]
    for z in sorted(events):
        if prev!=z and n==0:miss.append(z-prev)
        n+=events[z];prev=z
    assert n==0
    return [len(miss),math.fsum(miss),max(miss,default=0.)]
def tests():
    assert uncovered(.5,0,[(0,.5)])==[0,0.,0.]
    assert uncovered(0,2,[(0,.75),(1.25,2)])==[1,.5,.5]
    assert uncovered(0,1,[(-1,.5),(.5,1.5)])==[0,0.,0.]
    assert uncovered(0,1,[(.5,.5),(.5,.5)])==[2,1.,.5]
    return 4
def archived(reg,g):
    files=sorted(k for k in reg['pins'] if k.endswith('/decisions.jsonl'))
    assert len(files)==672 and files==sorted(reg['inventory'])
    byname=defaultdict(list);targets={};evidence={};short=[];frames=ticks=0;clock=0.
    match=read(H/'REGISTRATION.json')['cards']
    for loc in files:
        check(g);p=Path(loc);base=p.parents[3].name;tag,branch=p.parent.name.rsplit('-B',1)
        if base=='t1130_turn':
            name=tag
            if branch in ('1','2'):targets[name+':'+('L' if branch=='1' else 'R')]=loc
        else:
            name=tag+'_O'
            if base=='t1109_fork' and branch=='0':targets[name+':L']=loc
        assert match[name]['split']=='TRAIN'
        family=match[name]['layout']
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+family).encode()).hexdigest(),16)%100<60
        byname[name].append(loc);F=[];A=[];Q=[]
        with (x.ROOT/p).open() as stream:
            for t,raw in enumerate(itertools.islice(stream,7)):
                v=json.loads(raw);frame=v['frame'];frames+=1
                assert t==v['k'] and frame['step']==100*t and len(frame['packet'])==120
                clock=max(clock,abs(frame['time']-t/5))
                if t:
                    assert frame['previous_count']==100 and bits(frame['previous'])==bits(A[-1])
                    assert v['observation_hash']==digest([h['packet'] for h in F[-5:]]+[frame['packet']])
                    assert v['action_hash']==digest(v['command']['a'])
                F.append(frame);A.append(v['command']['a']);Q.append(v['query'])
                assert native(Q[-1])==Q[-1] and native(A[-1])==A[-1]
        if len(F)!=7:short.append(loc);continue
        with gzip.open(x.ROOT/p.with_name('ticks.jsonl.gz'),'rb') as stream:
            raw=list(itertools.islice(stream,600))
            assert len(raw)==600
            sign=hashlib.sha256(b''.join(raw)).hexdigest();ticks+=len(raw)
        evidence[loc]=([name,digest(F),digest(Q),digest(A[:-1]),sign],A,Q,v['command']['source'])
    assert targets==reg['targets'] and len(targets)==128 and clock<=1e-10 and ticks<=403200 and frames<=4704
    cases={}
    for key,path in targets.items():
        prefix,commands,queries,src=evidence[path]
        assert src=='frozen' and commands[-1]==queries[-1] and commands[0]==queries[0]
        assert all(bits(a)==bits([.76,.9 if key.endswith('R') else -.9]) for a in commands[1:6])
        original=queries[-1];held=native([.76,original[1]])
        assert bits(held)[4:]==bits(original)[4:]
        pool=byname[key[:-2]];alts=[]
        for p in sorted(pool):
            if p==path or p not in evidence:continue
            sig,u,q,_=evidence[p]
            if u[:6]!=commands[:6] or q!=queries or sig!=prefix:continue
            c=u[6];m=bits(held);a=bits(c)
            alts.append(dict(path=p,command=c,candidate=a==m,same_drive=a[:4]==m[:4],same_turn=a[4:]==m[4:]))
        cases[key]=dict(path=path,prefix=prefix,same_card_files=len(pool),alternatives=alts,original=original,candidate=held,
            change=held[0]-original[0],unchanged_turn=True)
    return cases,dict(early=sorted(short),frames=frames,tick_lines=ticks,clock_error=clock)
def train(g):
    n=full=seen=0;support=defaultdict(list)
    with (S/'manifest.jsonl').open() as f:
        for line in f:
            seen+=1
            split=re.search(r'"split"\s*:\s*"([A-Z]+)"',line).group(1)
            if split!='TRAIN':continue
            v=json.loads(line);n+=1;fam=v['layout_family_id']
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
            ok=v['label']['observed_steps']==300
            assert ok==v['label']['full']==v['eligible_regression']
            if ok:
                support[tuple(v['action_normalized'])].append((fam,v['decision_index']));full+=1
    pts=sorted(support)
    assert (seen,n,full,len(pts))==(4437,2214,709,677)
    radii=[]
    for p in pts:
        check(g);radii.append(min(math.dist(p,q) for q in pts if p!=q))
    rank=(95*len(pts)+99)//100
    r=sorted(radii)[rank-1];c=read(S/'support_contract.json')
    assert rank==644 and abs(r-.0618029965255788)<1e-12 and c['d_max']==.0618029965255788
    assert c['train_actions']==[list(a) for a in pts]
    return pts,support,r
def scalar(cases,g):
    pts,sources,rho=train(g);r=.0618029965255788
    for row in cases.values():
        check(g)
        for act,target in [('original','base_support'),('candidate','test_support')]:
            a,b=row[act];distance=[];ids=[];families=set();how=set();n=0
            for j,(u,v) in enumerate(pts):
                d=math.hypot(a-u,b-v);distance.append(d)
                if d<=r:
                    ids.append(j)
                    for fam,t in sources[(u,v)]:
                        families.add(fam);how.add(t);n+=1
            near=min(range(len(pts)),key=distance.__getitem__)
            row[target]=dict(nearest=near,distance=distance[near],inside=ids,train_rows=n,
                families=sorted(families),decisions=sorted(how),supported=distance[near]<=r)
        row['common_families']=[a for a in row['test_support']['families'] if a in row['base_support']['families']]
        pieces=[]
        for u,v in pts:
            h=abs(v-b)
            if h<=r:
                half=math.sqrt((r-h)*(r+h));pieces.append((u-half,u+half))
        row['uncovered']=uncovered(row['original'][0],a,pieces)
        if not row['test_support']['supported'] and a!=row['original'][0]:assert row['uncovered'][1]>0
    return rho
def aggregate(rows):
    groups={}
    for label in ['all','O','M','L','R','OL','OR','ML','MR']+sorted({k[6:11] for k in rows}):
        subset=[d for k,d in rows.items() if label in ['all',k[6:11],k.split(':')[0][-1],k.split(':')[1],k[-3]+k[-1]]]
        v=dict.fromkeys('old_out out no_change extra_prefixes with_alt exact drive_only turn_only at_k6 shared disconnected hole_inside'.split(),0)
        v['n']=len(subset);dist=[];base=[];delta=[];gap=[];longest=[]
        for d in subset:
            b,c=d['base_support'],d['test_support']
            dist.append(c['distance']);base.append(b['distance']);delta.append(d['change'])
            v['old_out']+=int(not b['inside']);v['out']+=int(not c['inside'])
            v['no_change']+=int(d['original']==d['candidate'])
            for a in d['alternatives']:
                v['extra_prefixes']+=1
                if a['candidate']:v['exact']+=1
                elif a['same_drive']:v['drive_only']+=1
                elif a['same_turn']:v['turn_only']+=1
            v['with_alt']+=int(len(d['alternatives'])>0)
            v['at_k6']+=int(6 in c['decisions']);v['shared']+=int(bool(d['common_families']))
            n,total,hole=d['uncovered'];gap.append(total);longest.append(hole)
            if n:
                v['disconnected']+=1
                if b['inside'] and c['inside']:v['hole_inside']+=1
        v.update(max_hole=max(longest),max_total=max(gap),best=min(dist),worst=max(dist),old_worst=max(base),delta=[min(delta),max(delta)])
        groups[label]=v
    assert len(groups)==17 and sum(v['n'] for k,v in groups.items() if k.startswith('F'))==128
    flags=dict(distance_pass=all(d['base_support']['supported'] and d['test_support']['supported'] for d in rows.values()),
               all_changed=all(d['change']!=0 for d in rows.values()),all_novel=all(not a['candidate'] for d in rows.values() for a in d['alternatives']))
    return groups,flags
def audit(g,stack):
    reg=read(REG);retired(reg);retired(read(O/'START.json'));verify(reg['pins'],g)
    assert (O/'RESULT.json').exists() and not (O/'AUDIT_START.json').exists()
    x.write(O/'AUDIT_START.json',dict(result=sha(O/'RESULT.json'),reg=sha(REG),**BASE,**x.identity()))
    n=tests();data,meta=archived(reg,g)
    frozen=read(O/'FROZEN.json')
    assert frozen['rows']==data
    radius=scalar(data,g);profiles,gates=aggregate(data)
    a=read(O/'RESULT.json')
    assert a['reg']==sha(REG) and a['cases']==sha(O/'CASES.json') and a['frozen']==sha(O/'FROZEN.json')
    assert a['resources']['device']=='cuda' and a['resources']['peak_bytes']>0
    assert a['synthetic']==n and a['gates']==gates and abs(radius-a['loo'])<=1e-12
    assert a['clock_error']<=1e-10 and a['frames']==meta['frames'] and a['early']==meta['early'] and a['tick_lines']==meta['tick_lines']
    case_error=same(data,read(O/'CASES.json'));summary_error=same(profiles,a['profiles'])
    assert read(O/'AUDIT_START.json')['result']==sha(O/'RESULT.json')
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',reg=sha(REG),result=sha(O/'RESULT.json'),cases=a['cases'],frozen=a['frozen'],
         start=sha(O/'AUDIT_START.json'),profiles=profiles,gates=gates,case_error=case_error,summary_error=summary_error,loo=radius,rank=644,
         synthetic=n,resources=g.stats(),**meta,**BASE,**x.identity()))
    print('independent',gates,case_error,summary_error,sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)

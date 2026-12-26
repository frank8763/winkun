"""Independent CPU event, support and within-prefix reconstruction. No primary metrics or path index."""
from t1140_continue import x,R,S,O,REG,BASE,run,check,retired,get
import gzip,json,math,hashlib
from collections import Counter,defaultdict
def hashof(a):
    return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def locate(hit,origin,last):
    if hit and hit-origin<=0:return 'P'
    if hit and hit-origin<=300:return '1'
    return '?' if last-origin<300 else '0'
def miss(j,c):
    if c==None:return 'none'
    valid=list(range(c-300,j-99))
    if not valid:return 'lag'
    grid=[v for v in valid if not v%100]
    if not grid:return 'grid'
    return 'timely' if max(grid)>=500 else 'start'
def tests():
    assert [locate(i,600,900) for i in [600,601,699,700,899,900,901]]==list('P111110')
    assert (locate(750,600,750),locate(None,600,750),locate(None,600,900))==('1','?','0')
    assert [miss(700,900),miss(699,900),miss(698,890),miss(590,715),miss(590,695)]==['timely','lag','grid','grid','start']
    assert [a for a in [.05,.04999] if a<.05]==[.04999]
    return 16
def episode(p,actor,unique):
    end=json.loads((p/'DONE.json').read_bytes());assert end['actor_sha']==actor
    n=end['steps'];assert 500<n<=900 and p.name==end['name']+'-B'+str(end['b'])
    hits=[[],[]];dist=[];reward=[];clock=[];te=ge=re=0.;finger=hashlib.sha256()
    with gzip.open(p/'ticks.jsonl.gz','rb') as f:
        for i,line in enumerate(f,1):
            v=json.loads(line)
            if i<=500:finger.update(line)
            assert i==v['step'] and (v['status']=='running' if i<n else v['status']==end['status'])
            assert bool(v['flags'][0])==bool(v['contact'])==(v['status']=='collision')
            te=max(te,abs(v['time']-i/500));clock.append(v['time'])
            ds=[0. if 'real_circle_obs_'+str(s) in v['contact'] else v['surface'][s] for s in (0,1)]
            assert ds==v['gap']
            for col,g in enumerate(ds):
                if g<.05:hits[col].append(i)
            dist.append(ds);assert len(v['terms'])==10 and abs(math.fsum(v['terms'])-v['reward'])<1e-10
            reward.append(math.fsum(v['terms']))
    assert len(clock)==n and te<=1e-10
    if not v['flags'][0]:assert n==900 and v['flags'][2]
    cause='timeout' if not v['contact'] else 'rear' if 'real_circle_obs_1' in v['contact'] else 'front'
    c=n if v['flags'][0] else None
    j=min(hits[0]+hits[1],default=None)
    ev=[min(h,default=None) for h in hits]+[j,c]
    which='none' if j==None else 'both' if j in hits[0] and j in hits[1] else 'rear' if j in hits[1] else 'front'
    marks=[];data=[];act=[];queries=[];frames=[]
    with (p/'decisions.jsonl').open() as f:
        for k,line in enumerate(f):
            d=json.loads(line);s=100*k;fr=d['frame'];frames.append(fr)
            assert k==d['k'] and s==fr['step']<n and fr['time']==(clock[s-1] if k else 0.)
            if k:assert fr['previous']==act[-1]
            data.append(fr['packet']);act.append(d['command']['a']);queries.append(d['query'])
            if k!=5 or end['b']==0:assert d['command']=={'a':queries[-1],'source':'frozen'}
            else:assert d['command']['key'][2]==end['b']
            if k<5:continue
            assert hashof(data[-6:])==d['observation_hash'] and hashof(act[-1])==d['action_hash']
            tag=(d['observation_hash'],d['action_hash']);assert tag not in unique;unique.add(tag)
            w=end['rows'][k-5];h=w['horizons'][2];r=w['r1'];last=min(s+300,n);length=last-s
            assert w['k']==k and w['step']==s and w['time']==fr['time']
            first=[min((e-s for e in ls if s<e<=last),default=None) for ls in hits]
            early=[any(e<=s for e in ls) for ls in hits];hit=bool(c and s<c<=s+300)
            assert h['prior_below']==early and h['first_below_steps']==first and h['h']==300
            assert h['n']==r['observed_steps']==length and h['cause']==(cause if hit else None)
            assert h['hit_step']==(length if hit else None) and r['collision']==hit
            assert h['full']==r['window_complete']==r['eligible_brier']==r['eligible_regression']==(length==300)
            y=int(hit) if hit or length==300 else None
            assert h['y']==r['y_collision']==y and h['censored']==('timeout' if y==None else None)
            assert r['censoring_reason']==(h['censored'] or 'none')
            assert r['terminal_status']==(end['status'] if last==n else 'window_complete')
            assert r['observed_until_s']==clock[last-1] and abs(r['observed_horizon_s']-length/500)<=1e-10
            es=[j for j in first if j]+([length] if hit else [])
            if es:assert abs(r['event_time_s']-min(es)/500)<=1e-10
            else:assert r['event_time_s']==None
            for col,name in enumerate(['front','rear']):
                ge=max(ge,abs(min(t[col] for t in dist[s:last])-r[name+'_clearance_m']))
            re=max(re,abs(math.fsum(reward[s:])-w['rtg']))
            marks.append(''.join(locate(e,s,n) for e in ev))
    assert len(marks)==len(end['rows'])==(n-1)//100-4 and ge<=1e-10 and re<=1e-8
    z=[tuple(1.-a for a in row[:48])+tuple(row[48:57]+row[117:119]) for row in data[:6]]
    dd=[min(row[:5]+row[43:48])*6 for row in data[:2]]
    speed=(dd[0]-dd[1])/.2 if max(dd)<6 else None
    windows=[]
    for e in ev:
        if not e or e<=500:windows.append(None);continue
        k=max(5,math.ceil(e/100)-3)
        windows.append([k,e-100*k,j-100*k,100*(k+3)<=n])
    return dict(first=ev,n=n,end=cause,initial=which,prior=bool(j and j<=500),marks=marks,warning=windows,
        reason=miss(j,c),pre=''.join(locate(e,400,n) for e in ev),G=math.fsum(reward[500:]),closing=speed,
        action=act[5],query=queries[5],history=hashof(data[:6]),prefix=hashof([act[:5],queries[:6]])),z,[te,ge,re],(finger.hexdigest(),hashof(frames[:6]))
def summaries(ids,data):
    rows=[data[k] for k in ids];z=Counter(n=len(ids),steps=sum(r['n'] for r in rows),windows=sum(len(r['marks']) for r in rows),prior=sum(r['prior'] for r in rows))
    for who in ['front','rear','timeout']:
        starts={k.rsplit('-B',1)[0] for k in ids if data[k]['end']==who}
        if starts:z[who+'_starts']=len(starts)
    for r in rows:
        z['end_'+r['end']]+=1;z['first_'+r['initial']]+=1;z[r['initial']+'_to_'+r['end']]+=1;z[r['reason']]+=1
        for col,ev in enumerate(r['first']):
            key='FRJC'[col]
            z.update(key+'_'+m[col] for m in r['marks'])
            if not ev:
                if r['n']<900:z[key+'_censored']+=1
                continue
            z[key]+=1
            pos=[i for i in range(500,r['n'],100) if i<ev<=i+300]
            if not pos:continue
            t=pos[0];j=r['first'][2];tags=['seen','joint' if j>=t+100 else 'late' if t<j else 'past']
            if t+100<=ev:tags.append('own')
            for t0 in tags:
                z[key+'_'+t0]+=1
                if t+300<=r['n']:z[key+'_'+t0+'_full']+=1
    return dict(z)
def pairdata(rows):
    pairs={}
    for b in range(1,9):
        for a in range(b):
            es=[rows[q]['first'] for q in (a,b)]
            flags=[int(len({(e[i] or 9999)<=cut for e in es})>1) for cut in (800,900) for i in (3,2)]
            aux=None
            if flags[2]:
                crash=a if es[0][-1] else b;ok=a+b-crash
                hit=rows[crash];safe=rows[ok];j=hit['first'][2];k=safe['first'][2] or 9999
                dg=safe['G']-hit['G']
                aux=[hit['end'],k>900,(j<=800)-(k<=800),(k>j)-(j>k),0 if abs(dg)<=1e-10 else 1 if dg>0 else -1,
                     j in range(600,801) and k in range(600,801)]
            pairs[str(a)+str(b)]=[flags,aux]
    return pairs
def actions(pt,branches):
    by={n:[v for k,v in vals.items() if all(int(i) in branches for i in k)] for n,vals in pt.items()}
    z=Counter(starts=len(by),pairs=sum(len(v) for v in by.values()))
    for i,f in enumerate(('C800','J800','C900','safe900')):
        n=[sum(v[0][i] for v in rows) for rows in by.values()]
        if sum(n):z[f]=sum(n);z[f+'_starts']=sum(t>0 for t in n)
    for who in ('rear','front'):
        hits=[[q for _,q in vals if q and q[0]==who] for vals in by.values()]
        n=sum(map(len,hits));safe=[sum(q[1] for q in t) for t in hits]
        if n:z[who]=n
        if sum(safe):z[who+'_safe']=sum(safe);z[who+'_safe_starts']=sum(t>0 for t in safe)
    for f,i in [('G',4),('early',2),('delay',3)]:
        z.update(f+str(row[i]) for vals in by.values() for _,row in vals if row)
        z.update('restricted_'+f+str(row[i]) for vals in by.values() for _,row in vals if row and row[5])
    return dict(z)
def diff(left,right,a,b):
    rear=lambda v:v['end']=='rear' and v['first'][3]<=800
    joint=lambda v:(v['first'][2] or 901)<=800
    return dict(frame=a[5]!=b[5],history=a!=b,nonrange=[v[-11:] for v in a]!=[v[-11:] for v in b],
        action=left['action']!=right['action'],query=left['query']!=right['query'],
        rear=rear(left)!=rear(right),joint=joint(left)!=joint(right),
        closing=None if left['closing']==None or right['closing']==None else right['closing']-left['closing'])
def speed(tab,tag):
    rows=[v for k,v in tab.items() if '-'+tag+'-' in k];sample=[v for k,v in tab.items() if k.endswith(tag+'-B0')]
    z=Counter(n=len(rows),families=len(sample))
    for v in sample:
        delta=v['closing']
        z['signal_'+('miss' if delta is None else '0' if abs(delta)<=1e-10 else '1' if delta>0 else '-1')]+=1
    for item in ['all','joint','rear']:
        pool=[r for r in rows if item=='all' or r[item]]
        for k,group in [(item,pool),(item+'_fixed',[r for r in pool if not r['action']])]:
            if group:
                z[k]=len(group)
                for field in ['frame','history','query','nonrange']:z[k+'_'+field]=sum(v[field] for v in group)
    return dict(z)
def audit(g,stack):
    retired(get('START'));assert not (O/'AUDIT_CONTINUED_START.json').exists()
    x.write(O/'AUDIT_CONTINUED_START.json',dict(reg=x.sha(REG),result=x.sha(O/'RESULT.json'),cases=x.sha(O/'CASES.json'),**x.identity(),**BASE))
    count=tests();reg=x.read(S/'REGISTRATION.json');cards=reg['cards'];train=x.read(S/'split_manifest.json')['TRAIN']
    data={};obs={};groups=defaultdict(list);pt={};pre=Counter();tab={};unique=set();err=[0.]*3
    for i,name in enumerate(sorted(cards)):
        fam=name.split('-V')[0]
        if int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100>=60:continue
        card=cards[name];assert fam in train and card['layout']==fam and card['split']=='TRAIN'
        root=S/'physical'/('slot'+str(i%16));proofs=set();rows=[]
        for b in range(9):
            check(g);key=name+'-B'+str(b);r,obs[key],errors,proof=episode(root/key,reg['actor_sha'],unique)
            proofs.add(proof);rows.append(r);data[key]=r;err=list(map(max,err,errors))
            for tag in ['all',r['end'],'V'+str(card['speed']),fam,['ordinary','edge'][int(card['edge'])],
                        'local' if b>=5 else 'wide' if b else 'B0']:groups[tag].append(key)
        assert len(proofs)==1 and len({tuple(v['action']) for v in rows})==9
        for col,f in enumerate('FRJC'):
            labels={r['pre'][col] for r in rows}
            if '0' in labels and '1' in labels:pre['mixed4_'+f]+=1
        if rows[0]['end']=='rear':
            pre['B0_rear']+=1
            for v in rows[1:]:
                what=v['end'] if v['first'][3] else 'safe' if not v['first'][2] else 'breach'
                pre['alternative_'+what]+=1
        pt[name]=pairdata(rows)
    for fam in train:
        for v in (1,2):
            name=fam+'-V'+str(v)
            if name not in cards:continue
            a=cards[fam+'-V0'];b=cards[name];assert all(a[f]==b[f] for f in ('pose','origin','goal','mirror','radius'))
            assert [i for i in range(5) if a['velocity'][i]!=b['velocity'][i]]==[2-v]
            for j in range(9):
                q=name+'-B'+str(j);p=fam+'-V0-B'+str(j)
                tab[q]=diff(data[p],data[q],obs[p],obs[q])
    profiles={k:summaries(ids,data) for k,ids in groups.items()}
    act={k:actions(pt,b) for k,b in [('all',range(9)),('wide',range(5)),('local',[0,5,6,7,8])]}
    sp={'rear':speed(tab,'V1'),'front':speed(tab,'V2')}
    src=get('RESULT');retired(src);primary=get('CASES');assert pt==primary['action_pairs']
    assert set(data)==set(primary['trajectories']) and set(tab)==set(primary['speed_pairs'])
    delta=0.
    for expected,k,fields in [(data,'trajectories',['G','closing']),(tab,'speed_pairs',['closing'])]:
        for key,w in expected.items():
            a=primary[k][key].copy();b=w.copy()
            for f in fields:
                u=a.pop(f);v=b.pop(f)
                if u==None or v==None:assert u==v
                else:delta=max(delta,abs(u-v))
            assert a==b,key
    assert delta<=1e-8 and src['profiles']==profiles and src['speeds']==sp and src['prefix']==pre and act==src['actions']
    rear=[r for r in data.values() if r['end']=='rear']
    flags={}
    for col,key in [(3,'C'),(2,'J')]:
        for full in [False,True]:
            flags[key+'_joint'+('_full' if full else '')]=all(any(t+100<=r['first'][2] and t<r['first'][col]<=t+300 and
                (not full or t+300<=r['n']) for t in range(500,r['n'],100)) for r in rear)
    pairs=[q for d in pt.values() for _,q in d.values() if q]
    flags.update({tag:bool(pairs) and all(v[i]>0 for v in pairs) for i,tag in enumerate(['early','delay','G'],2)})
    flags.update(rear_safe=any(v[0]=='rear' and v[1] for v in pairs),order=sp['rear'].get('signal_1',0)==32,control=sp['front'].get('signal_0',0)==8)
    assert flags==src['gates'] and len(unique)==src['unique']==2214 and len(pt)==72 and len(tab)==360 and len(rear)==230
    assert x.sha(O/'CASES.json')==get('AUDIT_CONTINUED_START')['cases']==src['cases'] and x.sha(O/'RESULT.json')==get('AUDIT_CONTINUED_START')['result']
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',start=x.sha(O/'AUDIT_CONTINUED_START.json'),tests=count,unique=len(unique),
        errors=err,max_difference=delta,profiles=profiles,actions=act,speeds=sp,prefix=pre,gates=flags,resources=g.stats(),**x.identity(),**BASE))
    print('audit',delta,len(data),len(tab),len(unique),flags)
if __name__=='__main__':run(audit)

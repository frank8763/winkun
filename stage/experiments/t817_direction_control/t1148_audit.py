"""T1148 independent CPU audit. No imports from the primary computation."""
import hashlib,json,math
from collections import Counter,defaultdict
from t1148_io import x,O,REG,MAN,DEV,SUP,S,H,U,V,BASE,run,retired,check,get

def disks(a,b,points,r):
    dx,dy=b[0]-a[0],b[1]-a[1]
    A=dx*dx+dy*dy
    near=math.inf;cuts=[]
    for u,v in points:
        near=min(near,math.hypot(b[0]-u,b[1]-v))
        if not A:continue
        rx,ry=a[0]-u,a[1]-v
        B=2*(dx*rx+dy*ry);C=rx*rx+ry*ry-r*r
        disc=B*B-4*A*C
        if disc>=0:
            half=math.sqrt(disc)
            cuts.append(((-B-half)/(2*A),(-B+half)/(2*A)))
    if A==0:return near,near<=r
    reached=0.
    while reached<1:
        nxt=max((v for u,v in cuts if u<=reached),default=-1.)
        if nxt<=reached:return near,False
        reached=nxt
    return near,True

def insert(y,q,bits):
    locked=[i for i in sorted(range(len(q)),key=lambda k:q[k]) if (1<<i)&bits]
    total=sum(y[i]>y[j] for n,i in enumerate(locked) for j in locked[n+1:])
    last=0
    for i in sorted(range(len(y)),key=lambda k:y[k]):
        if bits&(1<<i):continue
        costs=[sum(y[h]<y[i] for h in locked)]
        for h in locked:costs.append(costs[-1]+(1 if y[h]>y[i] else -1))
        best=min(costs);pos=costs.index(best)
        assert pos>=last
        last=pos;total+=best
    return total

def precedence(y,q,m):
    # A subset represents the chosen prefix. Remove each feasible final element in turn.
    greater=[sum(1<<j for j in range(9) if y[j]>yi) for yi in y]
    before=[(sum(1<<j for j in range(9) if q[j]<qi)&m) if m&(1<<i) else 0 for i,qi in enumerate(q)]
    dp=[1000]*512;dp[0]=0
    for prefix in range(1,512):
        for i in range(9):
            if (1<<i)&prefix and before[i]&prefix==before[i]:
                dp[prefix]=min(dp[prefix],dp[prefix^(1<<i)]+(greater[i]&prefix).bit_count())
    return dp[511]

def geometry(g):
    def digest(data):
        return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    fam=x.read(S/'split_manifest.json');cloud=set();first=set();rows={};starts=defaultdict(list);nt=nc=0
    with MAN.open() as f:
        for n,line in enumerate(f,1):
            if n%50==0:check(g)
            if not ('"split":"TRAIN"' in line or '"split":"DEVELOPMENT"' in line):continue
            a=json.loads(line);key=a['row_hash'];p=a['split'];family=a['layout_family_id']
            assert key==digest({k:v for k,v in a.items() if k!='row_hash'})
            assert p==x.partition(family) and family in fam[p]
            assert a['action_hash']==digest(a['action_normalized']) and a['label_hash']==digest(a['label'])
            assert a['eligible_regression']==a['label']['full']
            action=tuple(a['action_normalized'])
            if p=='TRAIN':
                nt+=1
                if a['label']['full']:
                    nc+=1;cloud.add(action)
                    if a['decision_index']==5:first.add(action)
            else:
                assert p=='DEVELOPMENT' and key not in rows
                rows[key]=a
                if a['decision_index']==5:
                    start,br=a['episode_id'].rsplit('-B',1)
                    assert start==a['start_id'] and int(br)==a['branch']
                    starts[start].append(key)
    assert (n,nt,nc,len(cloud),len(rows),len(starts))==(4437,2214,709,677,837,27)
    assert len({a['layout_family_id'] for a in rows.values()})==12
    contract=x.read(SUP);r=contract['d_max'];assert r==.0618029965255788
    assert set(map(tuple,contract['train_actions']))==cloud
    nearest=[]
    for u in cloud:
        check(g)
        nearest.append(min(math.dist(u,v) for v in cloud if v!=u))
    radius=sorted(nearest)[math.ceil(.95*len(nearest))-1]
    assert abs(radius-r)<=1e-12
    masks={};distances={};den=Counter();miss=Counter();delta=0.
    for row in contract['queries']:
        if row['split']!='DEVELOPMENT':continue
        h=row['row_hash'];a=rows[h];k=str(a['decision_index']);check(g)
        d=min(math.dist(a['action_normalized'],v) for v in cloud)
        assert h not in masks and (d<=r)==(row['distance']<=r)
        delta=max(delta,abs(d-row['distance']));distances[h]=[d];masks[h]=[d<=r]
        den[k]+=1
        if d>r:miss[k]+=1
    assert delta<=1e-12 and sum(miss.values())==44 and set(rows)==set(masks)
    for keys in starts.values():
        keys.sort(key=lambda h:rows[h]['branch'])
        assert [rows[k]['branch'] for k in keys]==list(range(9))
        root=rows[keys[0]]
        for key in keys:
            row=rows[key];assert row['observation_hash']==root['observation_hash'] and row['query']==root['action_normalized']
            near,span=disks(row['query'],row['action_normalized'],first,r)
            distances[key].append(near);masks[key]+=[near<=r,span]
            assert masks[key]==sorted(masks[key],reverse=True)
    return rows,starts,masks,distances,{k:[den[k],miss[k]] for k in den},len(first),radius,delta

def independently_count(g,rows,starts,flags):
    dev=json.loads(DEV.read_bytes());lookup={p['id']:p for p in dev}
    assert len(lookup)==len(dev)==243
    dif=0.;pairdata={};profiles={};states=0;costs={p:{0:0} for p in 'ABCN'}
    for name,keys in starts.items():
        check(g);truth=[];est=[];ends=[]
        for key in keys:
            item=rows[key];z=lookup.pop(item['episode_id']);lab=item['label']
            truth.append(lab['rtg']);est.append(z['pred']['split']);ends.append(lab['end'])
            assert ends[-1]==z['end'] and z['end'] in {'collision','timeout'}
            dif=max(dif,abs(truth[-1]-z['truth']))
        for j in range(1,9):
            for i in range(j):
                assert abs(truth[i]-truth[j])>1e-10 and est[i]!=est[j]
                bad=(truth[i]<truth[j])!=(est[i]<est[j])
                tag='D' if ends[i]!=ends[j] else 'S'
                pairdata[name+':'+str(i)+str(j)]=[not {i,j}.intersection({1,2,3,4}),tag,bad]+[
                    int(flags[keys[i]][k])+int(flags[keys[j]][k]) for k in (0,1,2)]
        ins={k:insert(truth,est,k) for k in range(512)}
        profiles[name]={}
        for col,p in enumerate('ABCN'):
            fixed=511 if p=='N' else int(''.join('1' if flags[h][col] else '0' for h in reversed(keys)),2)
            if p!='N':
                assert precedence(truth,est,fixed)==ins[fixed]
                states+=512
            curve=[999]*(fixed.bit_count()+1)
            subset=fixed
            while True:
                d=(subset^fixed).bit_count()
                curve[d]=min(curve[d],ins[subset])
                if not subset:break
                subset=(subset-1)&fixed
            profiles[name][p]=curve
            prev=costs[p]
            costs[p]={budget:min(prev[budget-j]+v for j,v in enumerate(curve) if budget-j in prev)
                      for budget in range(len(prev)+len(curve)-1)}
    assert not lookup and dif<=1e-8 and states==41472 and len(pairdata)==972
    assert sum(z[0] for z in pairdata.values())==270 and sum(z[2] for z in pairdata.values())==88
    tally={};curves={};bounds={}
    for scope in ('all','local'):
        data=[z for z in pairdata.values() if scope=='all' or z[0]]
        tally[scope]={}
        for j,p in enumerate('ABC',3):
            tally[scope][p]={}
            for t in ['S','D']:
                for c in range(3):
                    selected=[a[2] for a in data if a[1]==t and a[j]==c]
                    tally[scope][p][t+str(c)]=[len(selected),sum(selected)]
    for j,p in enumerate('ABCN',3):
        f=costs[p];curves[p]=[f[i] for i in sorted(f)]
        locked_errors=sum(z[2] for z in pairdata.values() if p=='N' or z[j]==2)
        bounds[p]=dict(fixed=max(f),loose=len(pairdata)-locked_errors,exact=len(pairdata)-f[0],
                       extra=min(k for k,v in f.items() if len(pairdata)-v>=924))
    assert bounds['N']['exact']==884
    return pairdata,profiles,dict(cross=tally,curves=curves,bounds=bounds),dif

def legacy_metadata():
    cases=x.read(H/'CASES.json')
    episodes=cases['episodes'];all_names={k.split(':')[0]+'-B'+b for k in cases['pairs'] for b in k.split(':')[1]}
    ends=Counter(episodes[k][2] for k in all_names)
    values=x.read(V/'RESULT.json')['pairs'];clear=x.read(U/'RESULT.json')['pairs']
    caseids={k for k,v in cases['pairs'].items() if v[3]}
    assert caseids=={r['pair'] for r in values}=={r['pair'] for r in clear}
    names=[k[:-3]+'-B'+b for k in caseids for b in k[-2:]]
    assert sorted(names)==sorted(p.split('/')[-2] for z in values for p in z['sources'])
    assert all(abs(sum(r['total_by_term'].values())-r['safe_return'])<=1e-10 for r in values)
    ns=set(names)
    return dict(all_episodes=sum(ends.values()),record_lines=sum(t*n for t,n in ends.items()),
        post500=sum((t-500)*n for t,n in ends.items()),uses=len(names),unique=len(ns),starts=len({k[:-3] for k in ns}),
        timeout=sum(episodes[k][0]=='timeout' for k in ns),qualified=len([k for k in ns if episodes[k][1]]),
        nonpositive={str(h):sorted(z['pair'] for z in clear if z[f'F_h{h}']['safe_mm']<=z[f'F_h{h}']['collision_mm']) for h in [100,200,300]},
        positive_return=sum(r['safe_return']>r['collision_return']+1e-10 for r in values),recorded_cap=x.read(V/'REGISTRATION.json')['limits']['steps'])

def audit(g,stack):
    assert sorted(p.stem for p in O.iterdir())==['CASES','MASKS','REGISTRATION','RESULT','START']
    ended=retired(get('START'))
    pins={k.lower():x.sha(O/(k+'.json')) for k in ('RESULT','CASES','MASKS')}
    x.write(O/'AUDIT_START.json',dict(reg=x.sha(REG),primary_retired=ended,**pins,**BASE,**x.identity()))
    assert [insert([1,2,3],[3,2,1],m) for m in (7,0,5)]==[3,0,2]
    assert [disks((0,0),(0,b),[(0,0),(0,b)],1.)[1] for b in [3,2,0]]==[False,True,True]
    rows,starts,flags,dist,steps,n,radius,delta=geometry(g)
    freeze=x.digest(flags)
    pairs,by,summary,dif=independently_count(g,rows,starts,flags)
    summary.update(steps=steps,k5_unique=n,legacy=legacy_metadata())
    check(g)
    assert all(x.sha(O/(k.upper()+'.json'))==v for k,v in pins.items())
    primary=get('RESULT');cases=get('CASES')
    assert retired(primary)==ended and primary['reg']==x.sha(REG) and primary['start']==x.sha(O/'START.json')
    assert primary['masks']==pins['masks'] and primary['cases']==pins['cases']
    assert x.dumps(flags)==x.dumps(get('MASKS')) and x.dumps(summary)==x.dumps(primary['summary'])
    assert x.dumps(cases['pairs'])==x.dumps(pairs) and x.dumps(cases['by_start'])==x.dumps(by)
    assert set(cases['distances'])==set(dist)
    de=max(abs(a-b) for h,v in dist.items() for a,b in zip(v,cases['distances'][h],strict=True))
    assert max(de,abs(radius-primary['radius']),primary['contract_diff'])<=1e-12 and primary['rtg_diff']<=1e-8
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',reg=x.sha(REG),start=x.sha(O/'AUDIT_START.json'),
        summary=summary,mask_digest=freeze,dist_diff=de,radius=radius,contract_diff=delta,rtg_diff=dif,
        fixtures=6,order_states=41472,subsets=13824,rows=837,pairs=972,full_comparison=True,
        **pins,resources=g.stats(),**BASE,**x.identity()))
    print('audit PASS',summary['bounds'],de,dif,x.sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)

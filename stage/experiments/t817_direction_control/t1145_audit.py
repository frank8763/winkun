"""CPU-only reconstruction from surface and contacts. No imports of the converter or primary calculations."""
from t1145_io import x,S,M,N,O,REG,get,BASE,run,retired,check
import gzip,json,math,hashlib,re
from collections import Counter,defaultdict
def digest(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def is_train(f):return int(hashlib.sha256(('T1091-R1-layout-split-v1|'+f).encode()).hexdigest(),16)%100<60
def cumulative():
    s=1.;f=r=0.;result=[];error=0.
    for z,w in [(0,.4),(-1,-.2),(.75,-.6)]:
        a=math.log1p(math.exp(z));p=1/(1+math.exp(-w))
        one=-math.expm1(-a/100)
        for j in range(100):
            f+=s*one*p;r+=s*one*(1-p);s*=1-one
        result.append([s,f,r]);error=max(error,abs(s+f+r-1))
    assert error<1e-12
    return result,error
def scores(parts,mode):
    gradients=[];loss=0.
    for i,(z,w) in enumerate([(0,.4),(-1,-.2),(.75,-.6)]):
        if i>=len(parts):gradients.append([0.,0.]);continue
        n,c,l=parts[i];a=math.log1p(math.exp(z));p=1/(1+math.exp(-w))
        if c in 'FR':
            width=100 if mode else 1
            # Differentiating the log of the probability mass at the observed offset.
            prev=(n-1 if mode else 0)/width
            v=math.exp(-a*prev)*(-math.expm1(-a/width))*(p if c=='F' else 1-p)
            loss-=math.log(v)
            gradients.append([(prev-1/(width*math.expm1(a/width)))/(1+math.exp(-z)),p-int(c=='F')])
        else:
            span=l/100 if mode else float(c=='S')
            loss+=a*span
            gradients.append([span/(1+math.exp(-z)),0.])
    return [loss,gradients]
def record(n,status,role,past,below):
    if role not in (None,'front','rear'):raise ValueError('not a single cause')
    assert bool(role)==(status=='collision')
    parts=[]
    for u in [100,200,300]:
        if n<=u-100:break
        length=min(n,u)+100-u;flag='S';count=length
        if n<=u:
            if role:flag={'front':'F','rear':'R'}[role]
            elif n<u or status=='missing':
                flag='?';count-=int(status=='missing')
        parts.append([length,flag,count])
    full=n==300 and status!='missing'
    first=[]
    for j in range(2):first.append(-1 if past[j] else below[j] or (0 if full else -2))
    assert sum(c in ['F','R'] for _,c,l in parts)==int(bool(role))
    return dict(status=status,parts=parts,prior=past,below=below,first=first,brier=full,regression=full,
                bin=scores(parts,False),step=scores(parts,True))
def fixtures():
    result={}
    for role in ['rear','front','arrival','missing','offroad','timeout']:
        for i in [1,99,100,101,199,200,201,299,300,301]:
            end=role if i<301 else 'window_complete'
            event=end if end in ['front','rear'] else None
            result['probe:'+str(i)+':'+role]=record(min(i,300),'collision' if event else end,event,[False]*2,[None]*2)
    for role in ['both','other']:
        try:record(99,'collision',role,[False]*2,[None]*2)
        except ValueError:continue
        raise AssertionError
    return result
def index():
    m={}
    with (M/'manifest.jsonl').open() as f:
        for i,line in enumerate(f,1):
            if re.search(r'"split"\s*:\s*"([A-Z]+)"',line).group(1)!='TRAIN':continue
            a=json.loads(line);assert is_train(a['layout_family_id'])
            assert digest({k:z for k,z in a.items() if k!='row_hash'})==a['row_hash']
            m[(a['start_id'],a['branch'],a['decision_index'])]=a
    assert len(m)==2214 and i==4437;return m
def physical(folder,ds,control,actor,seen,man):
    done=json.loads((folder/'DONE.json').read_bytes());N=done['steps']
    assert done['actor_sha']==actor and done['name']+'-B'+str(done['b'])==folder.name
    assert len(ds)==(N-1)//100+1 and 500<N<=(1800 if control else 900)
    times=[];dist=[];breach=[[],[]];reward=[];err=0.;re=0.;finger=hashlib.sha256()
    with gzip.open(folder/'ticks.jsonl.gz') as f:
        for step,line in enumerate(f,1):
            if step<=500:finger.update(line)
            v=json.loads(line);assert step==v['step'] and v['status']==('running' if step<N else done['status'])
            assert bool(v['contact'])==bool(v['flags'][0])==(v['status']=='collision')
            assert v['entered']==ds[(step-1)//100]['command']['a']
            err=max(err,abs(v['time']-step/500));times.append(v['time'])
            z=[0. if 'real_circle_obs_'+str(j) in v['contact'] else v['surface'][j] for j in range(2)]
            assert z==v['gap'] and all(math.isfinite(a) for a in z)
            for j in range(2):
                if z[j]<.05:breach[j].append(step)
            dist.append(z);reward.append(math.fsum(v['terms']));assert abs(reward[-1]-v['reward'])<1e-10
    assert N==step and err<1e-10
    role={():None,('real_circle_obs_1',):'rear',('real_circle_obs_0',):'front'}[tuple(v['contact'])]
    assert role or (N==(1800 if control else 900) and done['status']=='timeout')
    packets=[];rows={}
    for k,d in enumerate(ds):
        fr=d['frame'];t=100*k;packets.append(fr['packet']);cmd=d['command']
        assert k==d['k'] and t==fr['step'] and fr['time']==(times[t-1] if k else 0.) and len(packets[-1])==120
        if k:assert fr['previous']==ds[k-1]['command']['a']
        if k==5 and done['b']:assert cmd['key'][2]==done['b']
        else:assert cmd==dict(a=d['query'],source='frozen')
        if k<5 or (control and k!=5):continue
        obs=digest(packets[-6:]);action=digest(cmd['a'])
        assert obs==d['observation_hash'] and action==d['action_hash'] and (obs,action) not in seen
        seen.add((obs,action))
        w=done['rows'][k-1 if control else k-5];r=w['r1']
        assert w['time']==times[t-1] and w['k']==k and w['step']==t and len(w['horizons'])==3
        scores0=[any(i<=t for i in a) for a in breach]
        for bound,h in zip([100,200,300],w['horizons']):
            last=min(N,t+bound);n=last-t;full=n==bound
            event=role if last==N else None
            y=1 if event else 0 if full else None
            near=[next((j-t for j in a if t<j<=last),None) for a in breach]
            assert h['h']==bound and h['n']==n and h['full']==full and h['cause']==event and h['y']==y
            assert h['first_below_steps']==near and h['prior_below']==scores0 and h['hit_step']==(n if event else None)
            assert h['censored']==('timeout' if y is None else None)
            assert h['hazard']==(y if N>t+bound-100 else None)
            assert h['warning']==(t==500 and event=='rear' and n>=100 and not any(scores0))
        status=done['status'] if last==N else 'window_complete'
        assert r['terminal_status']==status and r['observed_steps']==n and r['y_collision']==y
        assert r['censoring_reason']==('timeout' if y is None else 'none')
        assert r['eligible_brier']==r['eligible_regression']==r['window_complete']==full
        assert r['observed_until_s']==times[last-1] and abs(r['observed_horizon_s']-n/500)<=1e-10
        for j,name in enumerate(['front','rear']):assert abs(min(a[j] for a in dist[t:last])-r[name+'_clearance_m'])<1e-10
        G=math.fsum(reward[t:]);re=max(re,abs(G-w['rtg']))
        rec=record(n,status,event,scores0,near)
        rec.update(obs=obs,action=action,G=G,y=y,cause=event,hit=n if event else None)
        if not control:
            a=man.pop((done['name'],done['b'],k));lab=a['label']
            assert a['action_hash']==action and a['observation_hash']==obs and a['eligible_regression']==full
            assert lab['y']==y and lab['cause']==event and lab['observed_steps']==n and lab['hit_step']==rec['hit']
            assert lab['full']==full and lab['prior_below']==scores0 and lab['censored']==h['censored'] and abs(lab['rtg']-G)<=1e-8
            assert lab['end_step']==N and lab['end']==done['status'] and digest(lab)==a['label_hash']
        rows[folder.name+':'+str(k)]=rec
    assert re<1e-8
    safe=None if control else not any(breach) and role is None
    return rows,[role or 'timeout',safe,N],finger.hexdigest(),err,re
def contrast(rows,outcomes):
    pairs={};summary={}
    keys=sorted({k.split('-B')[0] for k in outcomes if k.startswith('T1097-')})
    for key in keys:
        entries=[key+'-B'+str(i) for i in range(9)];u=[rows[s+':5'] for s in entries]
        assert len(set(d['obs'] for d in u))==1 and len(set(d['action'] for d in u))==9
        for j in range(1,9):
            for i in range(j):
                l,r=u[i],u[j];a,b=outcomes[entries[i]],outcomes[entries[j]]
                assert l['y']!=None and r['y']!=None
                base=l['cause']!=r['cause']
                coarse=[v[1] for v in l['parts']]!=[v[1] for v in r['parts']]
                fine=l['parts']!=r['parts']
                assert coarse==(l['bin'][1]!=r['bin'][1]) and fine==(l['step'][1]!=r['step'][1])
                lag=abs(a[2]-b[2]) if fine and not base else None
                pairs[key+':'+str(i)+str(j)]=[base,coarse,fine,(a[0]=='timeout')!=(b[0]=='timeout'),a[1]!=b[1],l['cause'] if lag else None,lag]
    assert len(pairs)==2592
    for scope in ['local','all']:
        items={k:v for k,v in pairs.items() if scope=='all' or set(k[-2:])<=set('05678')}
        z={'pairs':len(items)}
        for i,s in enumerate(['whole','bin','step','contact','clear']):
            z[s]=sum(j[i] for j in items.values())
            z[s+'_starts']=len({key[:-3] for key,q in items.items() if q[i]})
        for i,s in enumerate(['whole','bin','step']):
            for j,t in [(3,'contact'),(4,'clear')]:z[t+'_'+s]=sum(v[i] and v[j] for v in items.values())
        for role in ['front','rear']:
            z[role+'_bin']=sum(v[5]==role and v[1] for v in items.values())
            z[role+'_extra']=sum(v[5]==role and not v[1] for v in items.values())
        alts=[outcomes[k[:-3]+'-B'+k[-1]] for k in items if k[-2]=='0' and outcomes[k[:-3]+'-B0'][0]=='rear']
        z['rear_B0']=len(alts);z['rescued']=sum(v[1] for v in alts)
        summary[scope]=z
    return pairs,summary
def summarize(rows,outcomes,profiles):
    train={k:v for k,v in rows.items() if k.startswith('T1097')}
    phases=[Counter(v['parts'][j][1] for v in train.values() if len(v['parts'])>j) for j in range(3)]
    counts=dict(full=sum(a['regression'] for a in train.values()),censored=sum(v['y'] is None for v in train.values()),
        segments=sum(len(v['parts']) for v in train.values()),
        observed_before_censor=sum(sum(c=='S' for n,c,e in v['parts']) for v in train.values() if v['y'] is None))
    events=Counter()
    for k,v in train.items():
        if v['hit']:events[k.split(':')[0]]+=1
    for c in ['front','rear']:
        counts[c]=sum(u['cause']==c for u in train.values())
        counts[c+'_full']=sum(u['cause']==c and u['hit']==300 for u in train.values())
    fast=[];slow=[]
    for name,(role,valid,n) in outcomes.items():
        if name.startswith('T1109') and role=='rear':
            rec=rows[name+':5']
            if '-V0-' in name:assert rec['y']==0 and n>800;slow.append(n)
            else:assert rec['cause']=='rear' and rec['hit']>200 and n<800;fast.append(n-700)
    assert len(fast)==12 and min(fast)==11 and max(fast)==92 and sorted(slow)==[894,899]
    a=profiles['all']
    gates=dict(software=True,rescue=a['rescued']>0,contact=a['contact']>0 and a['contact_step']==a['contact'],
               clear=a['clear']>0 and a['clear_step']==a['clear'])
    return dict(counts=counts,phases=[dict(c) for c in phases],contacts=len(events),multiplicity={str(k):v for k,v in Counter(events.values()).items()},
                fast=sorted(fast),slow=sorted(slow),profiles=profiles,gates=gates)
def same(a,b,key=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(key,list(set(a)^set(b))[:3])
        return max((same(v,b[k],key+'/'+k) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b),key
        return max((same(v,w,key) for v,w in zip(a,b)),default=0.)
    if isinstance(a,float):
        e=abs(a-b);assert e<=(1e-8 if key.endswith('/G') else 1e-10),(key,a,b)
        if '/step' in key or '/bin' in key:assert (a==0)==(b==0),key
        return e
    assert a==b and type(a)==type(b),(key,a,b)
    return 0.
def audit(g,stack):
    reg=get('REGISTRATION');retired(get('START'));start=O/'AUDIT_START.json'
    assert not start.exists() and not (O/'INDEPENDENT.json').exists()
    x.write(start,dict(reg=x.sha(REG),cases=x.sha(O/'CASES.json'),result=x.sha(O/'RESULT.json'),**BASE,**x.identity()))
    rows=fixtures();mass,merr=cumulative();seen=set();quarantine=[];outcomes={};man=index();clk=ge=0.;frames=steps=0
    for src in [S,N]:
        control=src==N;cards=x.read(src/'REGISTRATION.json')['cards']
        for i,k in enumerate(sorted(cards)):
            if cards[k]['split']!='TRAIN':continue
            assert is_train(cards[k]['layout'])
            for b in range(5 if control else 9):
                check(g);key=k+'-B'+str(b);p=src/'physical'/('slot'+str(i%16))/key
                assert p==x.ROOT/reg['paths'][key]
                ds=list(map(json.loads,(p/'decisions.jsonl').read_text().splitlines()));frames+=len(ds)
                if b==0:base=ds
                assert ds[:5]==base[:5] and ds[5]['frame']==base[5]['frame'] and ds[5]['query']==base[5]['query']
                if control and b:
                    assert ds[5]==base[5] and ds[6]['frame']==base[6]['frame'] and ds[6]['command']['source']=='fixed'
                    quarantine.append(key);continue
                window,final,sig,err,reward=physical(p,ds,control,reg['actor'],seen,man)
                if b==0:fingerprint=sig
                assert sig==fingerprint
                rows.update(window);outcomes[key]=final;steps+=final[2];clk=max(clk,err);ge=max(ge,reward)
    assert not man and len(seen)==2246 and len(rows)==2306 and len(outcomes)==680 and len(quarantine)==128
    assert frames<=8712 and steps<=640800
    pairs,profiles=contrast(rows,outcomes);summary=summarize(rows,outcomes,profiles)
    check(g);r=get('RESULT');retired(r)
    assert r['reg']==x.sha(REG) and r['cases']==get('AUDIT_START')['cases']==x.sha(O/'CASES.json')
    assert x.sha(O/'RESULT.json')==get('AUDIT_START')['result'] and frames==r['frames']
    diff=same(dict(windows=rows,episodes=outcomes,quarantined=sorted(quarantine),pairs=pairs),get('CASES'))
    assert summary==r['summary'];de=same(mass,r['mass'])
    assert max(de,merr,r['mass_error'])<=1e-12
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',start=x.sha(start),summary=summary,frames=frames,
        clock_error=clk,case_error=diff,reward_error=ge,steps=steps,mass_error=merr,mass_diff=de,resources=g.stats(),**BASE,**x.identity()))
    print('independent',summary['gates'],diff,x.sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)

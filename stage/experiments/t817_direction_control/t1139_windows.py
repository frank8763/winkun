"""T1139 rolling event supervision. No actor or simulator calls."""
import json,fcntl,gzip,math
from collections import Counter,defaultdict
from t1139_io import x,R,O,H,REG,BASE,run,check
def mark(j,t,n):
    if j is not None and j<=t:return 'P'
    if j is not None and j<=t+300:return '1'
    return '0' if n-t>=300 else '?'
def loss(j,c,a):
    if not c:return None
    if c-j>200:return 'lag'
    k=(c-300+99)//100
    if k*100>j-100:return 'grid'
    return 'start' if k<a and a*100>j-100 else 'timely'
def synthetic():
    assert [mark(500+i,500,900) for i in [0,1,99,100,299,300,301]]==list('P111110')
    assert mark(None,500,799)=='?' and mark(None,500,800)=='0' and mark(799,500,799)=='1'
    assert [loss(700,900,6),loss(700,901,6),loss(750,925,6),loss(699,800,6)]==['timely','lag','grid','start']
    assert not .05<.05 and .049999<.05
    return 15
def inspect(dev,path,ref,actor):
    p=x.ROOT/path;done=x.read(p.with_name('DONE.json'));assert done['actor_sha']==actor
    with gzip.open(p,'rb') as f:rows=list(map(json.loads,f))
    with p.with_name('decisions.jsonl').open() as f:ds=list(map(json.loads,f))
    n=len(rows);assert n==done['steps']==ref['steps'] and n<=1800 and len(ds)==(n+99)//100==len(done['rows'])+1
    assert all(z['step']==i and (z['status']=='running' if i<n else z['status']==done['status']) for i,z in enumerate(rows,1))
    assert rows[-1]['contact']==ref['contact'] and bool(ref['contact'])==(done['status']=='collision')
    dt=max(abs(z['step']*.002-z['time']) for z in rows);assert dt<=1e-10
    packets=[d['frame']['packet'] for d in ds];q=[d['query'] for d in ds];u=[d['command']['a'] for d in ds]
    for k,d in enumerate(ds):
        assert k==d['k'] and d['frame']['step']==100*k and abs(d['frame']['time']-.2*k)<1e-10 and len(packets[k])==120
        if k:
            assert x.digest(packets[max(0,k-5):k+1])==d['observation_hash'] and x.digest(u[k])==d['action_hash']
            assert max(abs(a-b) for a,b in zip(packets[k][117:119],u[k-1]))<=1e-7
    t=dev.t;pack=dev.tensor(packets);gap=dev.tensor([z['gap'] for z in rows])
    z=t.cat([1-pack[:,:48],pack[:,48:57],pack[:,117:119]],1)
    assert z.shape==(len(ds),59) and z.isfinite().all() and gap.isfinite().all()
    # CUDA batched 300-step minimum and first entry. Padding is always above threshold.
    grid=t.arange(100,n,100,device=dev.dev)[:,None]+t.arange(300,device=dev.dev)[None,:]
    windows=gap[grid.clamp(max=n-1)].masked_fill((grid>=n)[:,:,None],float('inf'))
    mins=windows.amin(1).tolist()
    near=t.where(windows<.05,1+(grid-grid[:,:1])[:,:,None],301).amin(1).tolist()
    first=t.where(gap<.05,t.arange(1,n+1,device=dev.dev)[:,None],n+1).amin(0).tolist()
    first=[j if j<=n else None for j in first];assert first==ref['first']
    j=min(filter(None,first),default=None);c=n if ref['contact'] else None
    assert (not c or j and j<=c) and ref['full']==(not j and not c and n==1800 and done['status']!='offroad')
    ev=first+[j,c];marks=[];err=0.
    for k,w in enumerate(done['rows'],1):
        s=k*100;m=min(n,s+300);a=w['horizons'][2];b=w['r1']
        assert w['step']==s and w['k']==k and abs(w['time']-s*.002)<1e-10
        code=''.join(mark(e,s,n) for e in ev);marks.append(code)
        hit=code[3]=='1';full=m-s==300;cause=ref['end'] if hit else None
        assert a['h']==300 and a['n']==b['observed_steps']==m-s and a['cause']==cause
        assert a['full']==b['window_complete']==b['eligible_regression']==b['eligible_brier']==full
        assert a['y']==b['y_collision']==(1 if hit else 0 if full else None)
        assert a['prior_below']==[v=='P' for v in code[:2]] and a['hit_step']==(m-s if hit else None)
        loc=[v if v<=300 else None for v in near[k-1]];assert loc==a['first_below_steps']
        status='window_complete' if m<n else done['status']
        assert b['terminal_status']==status and a['censored']==(status if not full and not hit else None)
        assert b['censoring_reason']==(a['censored'] or 'none') and b['collision']==hit
        assert abs(b['observed_until_s']-m*.002)<1e-10 and abs(b['observed_horizon_s']-(m-s)*.002)<1e-10
        ee=min(filter(None,loc+[a['hit_step']]),default=None)
        assert b['event_time_s']==None if ee==None else abs(b['event_time_s']-ee*.002)<1e-10
        err=max(err,abs(mins[k-1][0]-b['front_clearance_m']),abs(mins[k-1][1]-b['rear_clearance_m']))
    assert err<=1e-10
    # Earliest observed positive maximises both leads and has the longest available suffix.
    alarms={}
    for a in (5,6,7):
        out=[]
        for i,e in enumerate(ev):
            k=next((k for k in range(a,len(ds)) if marks[k-1][i]=='1'),None)
            out.append(None if not k else [k,e-100*k,j-100*k,n>=100*k+300])
        alarms[str(a)]=[out,loss(j,c,a)]
    return dict(n=n,end=ref['end'],first=ev,marks=marks,alarms=alarms), (z,q,u),dt,err
def diff(ab,k):
    (x1,q1,u1),(x2,q2,u2)=ab
    flags=(x1[:k+1]!=x2[:k+1])
    return [bool(v) for v in [flags[-1,:48].any(),flags[-1,48:57].any(),flags[-1,57:].any(),
        flags[-6:].any(),flags.any(),flags[:,48:].any(),q1[k]!=q2[k],u1[k]!=u2[k]]]
def compare(a,b,ab,branch):
    ans={}
    if branch:
        assert not any(diff(ab,5)) and diff(ab,6)==[False]*7+[True]
        ans['same5']=[i for i in range(4) if {a['marks'][4][i],b['marks'][4][i]}=={'0','1'}]
        ans['k7']=diff(ab,7) if min(a['n'],b['n'])>700 else None
    for i in ([2] if branch else [1,2]):
        for start in [6,7]:
            s='FRJ'[i]+str(start);ans[s]=None
            for k in range(start,1+min(len(a['marks']),len(b['marks']))):
                if min(a['n'],b['n'])<100*k+300:break
                if 'P' in (a['marks'][k-1][2],b['marks'][k-1][2]):break
                l,r=a['marks'][k-1][i],b['marks'][k-1][i]
                if {l,r}!={'0','1'}:continue
                e=a if l=='1' else b
                if e['first'][2]-100*k>=100:
                    ans[s]=[k,int(l)-int(r),diff(ab,k)];break
    return ans
def summarize(tra,meta,pairs,speeds):
    groups=defaultdict(Counter)
    for key,row in tra.items():
        root,br=key.rsplit('/',1);v=meta[root]
        labs=['all',br,br+v['arm'],br+v['side'],br+v['width'],br+'V'+str(v['speed']),br+root.split('-')[1]]
        if v['natural']['end']=='rear' and v['width']=='narrow':labs.append(br+'narrow_rear')
        if v['hold']['contact'] and not v['original']['contact']:labs.append(br+'added')
        if v['hold']['full']!=v['original']['full']:labs.append(br+'flip')
        z=Counter(n=1,steps=row['n'],windows=len(row['marks']),no_contact_breach=int(bool(row['first'][2] and not row['first'][3])))
        for i,f in enumerate('FRJC'):
            if row['first'][i]:z[f]+=1
            elif row['n']<1800:z[f+'_short_absent']+=1
            for m in row['marks']:z[f+'_'+m[i]]+=1
        for a,(warning,why) in row['alarms'].items():
            if why:z[a+'_'+why]+=1
            for f,w in zip('FRJC',warning):
                if not w:continue
                k,lead,before,full=w
                for suffix,flag in [('seen',True),('own',lead>=100),('joint',before>=100),('late',0<before<100),('past',before<=0)]:
                    if flag:
                        z[a+f+'_'+suffix]+=1
                        if full:z[a+f+'_'+suffix+'_full']+=1
        for label in labs:groups[label].update(z)
    counters={}
    for kind,rows in [('branch',pairs),('speed',speeds)]:
        z=Counter(n=len(rows))
        for key,row in rows.items():
            if kind=='branch':
                v=meta[key];truth=int(v['hold']['full'])-int(v['original']['full'])
                for i in row['same5']:z['alias5_'+'FRJC'[i]]+=1
                if row['k7']:
                    for f,w in zip(['range','self','prev','six','history','nonrange','query','cmd'],row['k7']):z['k7_'+f]+=int(w)
            for m in (['J6','J7'] if kind=='branch' else ['J6','J7','R6','R7']):
                h=row[m]
                if h:
                    z[m]+=1;z[m+'_at'+str(h[0])]+=1
                    for f,w in zip(['range','self','prev','six','history','nonrange','query','cmd'],h[2]):z[m+'_'+f]+=int(w)
                    z[m+'_frame']+=int(any(h[2][:3]))
                if kind=='branch':
                    y=h[1] if h else 0
                    z[m+('_correct' if truth and y==truth else '_stable' if not truth and not y else '_false' if not truth else '_miss' if not y else '_reverse')]+=1
        counters[kind]=dict(z)
    allz=groups['all']
    gates={m:allz['6'+m[0]+'_joint'+m[1:]]==allz[m[0]] for m in ('C','J','C_full','J_full')}
    for m in ['J6','J7']:gates[m+'_pairs']=counters['branch'].get(m+'_correct',0)==6 and counters['branch'].get(m+'_stable',0)==122
    return dict(profiles={k:dict(v) for k,v in groups.items()},contrasts=counters,gates=gates)
def primary(g,stack):
    assert set(O.iterdir())=={REG};reg=x.read(REG)
    from t1098_fit import Device
    from t1093_gpu import smi
    for p in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    tests=synthetic();dev=Device(g);assert dev.gpu;stack.enter_context(dev.t.inference_mode())
    meta=x.read(H/'analysis/CASES.json');tra={};inp={};pairs={};speeds={};dt=err=0.
    for key,paths in reg['pairs'].items():
        for path,br,label in zip(paths,'BH',['original','hold']):
            check(g);dev.check();id=key+'/'+br
            tra[id],inp[id],a,b=inspect(dev,path,meta[key][label],reg['actor']);dt=max(dt,a);err=max(err,b)
    for key in meta:
        check(g);dev.check()
        a,b=[key+'/'+br for br in 'BH'];pairs[key]=compare(tra[a],tra[b],(inp[a],inp[b]),True)
        if '-V0_' in key:
            for br in 'BH':
                a=key+'/'+br;b=a.replace('-V0_','-V1_');speeds[a]=compare(tra[a],tra[b],(inp[a],inp[b]),False)
    result=summarize(tra,meta,pairs,speeds);z=result['profiles']['all']
    assert z['n']==256 and len(pairs)==len(speeds)==128 and z['steps']<=460800 and z['windows']<=4352
    assert z.get('6C_joint',0)==z.get('6_timely',0)
    x.write(O/'CASES.json',dict(trajectories=tra,branch=pairs,speed=speeds))
    x.write(O/'RESULT.json',dict(status='COMPUTED',reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),
        tests=tests,clock_error=dt,gap_error=err,device=dev.summary(),**result,**x.identity(),**BASE))
    print('primary',z['steps'],z['windows'],result['gates'],dev.dev)
if __name__=='__main__':run(primary)

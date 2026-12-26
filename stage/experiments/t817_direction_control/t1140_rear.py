"""T1140 T1097 TRAIN only. GPU event and packet reductions on sealed data."""
from t1140_io import x,S,O,R,BASE,REG,run,check
from collections import Counter,defaultdict
from itertools import combinations
import json,hashlib,gzip,math,fcntl
def flag(j,t,n):
    if j and j<=t:return 'P'
    if j and j<=t+300:return '1'
    return '0' if n>=t+300 else '?'
def why(j,c):
    if not c:return 'none'
    if c-j>200:return 'lag'
    if ((c-300+99)//100)*100>j-100:return 'grid'
    return 'start' if j<600 else 'timely'
def sign(v):return int(v>1e-10)-int(v< -1e-10)
def synthetic():
    assert ''.join(flag(j,500,900) for j in (500,501,599,600,799,800,801))=='P111110'
    assert [flag(None,500,799),flag(None,500,800),flag(790,500,790)]==['?','0','1']
    assert [why(600,800),why(600,801),why(601,801),why(599,700)]==['timely','lag','grid','start']
    assert sign(1e-10)==0 and not .05<.05 and .0499999<.05
    return 15
def read(dev,p,actor):
    with gzip.open(p/'ticks.jsonl.gz') as f:a=list(map(json.loads,f))
    with (p/'decisions.jsonl').open() as f:d=list(map(json.loads,f))
    done=x.read(p/'DONE.json');n=len(a);b=done['b']
    assert done['actor_sha']==actor and p.name==done['name']+'-B'+str(b)
    assert 500<n==done['steps']<=900 and len(d)==(n+99)//100==len(done['rows'])+5
    assert all(z['step']==i and z['status']==('running' if i<n else done['status']) for i,z in enumerate(a,1))
    err=max(abs(z['time']-.002*z['step']) for z in a);assert err<=1e-10
    end={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear',():'timeout'}[tuple(a[-1]['contact'])]
    c=n if end!='timeout' else None
    assert (c and done['status']=='collision') or (not c and done['status']=='timeout' and n==900)
    packs=[v['frame']['packet'] for v in d];u=[v['command']['a'] for v in d];q=[v['query'] for v in d]
    for k,v in enumerate(d):
        f=v['frame'];assert v['k']==k and f['step']==100*k and abs(f['time']-.2*k)<1e-10 and len(packs[k])==120
        if k:assert f['previous']==u[k-1] and max(abs(y-z) for y,z in zip(packs[k][117:119],u[k-1]))<=1e-7
        if k==5 and b:
            assert v['command']['source']==('wide' if b<=4 else 'local')
        else:assert v['command']['source']=='frozen' and u[k]==q[k]
        if k>=5:assert v['observation_hash']==x.digest(packs[k-5:k+1]) and v['action_hash']==x.digest(u[k])
    t=dev.t;raw=dev.tensor(packs);z=t.cat((1-raw[:,:48],raw[:,48:57],raw[:,117:119]),dim=1)
    assert z.shape==(len(d),59) and z.isfinite().all()
    dist=t.cat((1-z[:2,:5],1-z[:2,43:48]),1).amin(1)*6
    v=(dist[0]-dist[1]).item()*5 if dist.max().item()<6 else None
    data=dev.tensor([r['gap']+[r['reward']] for r in a]);gap=data[:,:2]
    assert data.isfinite().all()
    first=t.where(gap<.05,t.arange(1,n+1,device=dev.dev)[:,None],n+1).amin(0).tolist()
    first=[p if p<=n else None for p in first];j=min(filter(None,first),default=None);ev=first+[j,c]
    assert not c or j and j<=c
    grid=t.arange(500,n,100,device=dev.dev)[:,None]+t.arange(300,device=dev.dev)[None,:]
    window=gap[grid.clamp(max=n-1)].masked_fill((grid>=n)[:,:,None],float('inf'))
    mins=window.amin(1).tolist()
    near=t.where(window<.05,1+(grid-grid[:,:1])[:,:,None],301).amin(1).tolist()
    returns=data[:,2].flip(0).cumsum(0).flip(0)[500::100].tolist()
    marks=[];ids=[];ge=re=0.
    for k,w in enumerate(done['rows'],5):
        s=100*k;last=min(n,s+300);full=last==s+300;hit=bool(c and last==c)
        code=''.join(flag(e,s,n) for e in ev);marks.append(code);h=w['horizons'][-1];r=w['r1']
        assert w['k']==k and w['step']==s and w['time']==d[k]['frame']['time']
        assert h['h']==300 and h['n']==r['observed_steps']==last-s and h['prior_below']==[v=='P' for v in code[:2]]
        assert h['full']==r['window_complete']==r['eligible_brier']==r['eligible_regression']==full
        assert h['y']==r['y_collision']==(1 if hit else 0 if full else None) and h['cause']==(end if hit else None)
        assert h['censored']==(done['status'] if not full and not hit else None) and r['censoring_reason']==(h['censored'] or 'none')
        assert r['terminal_status']==('window_complete' if n>last else done['status']) and h['hit_step']==(last-s if hit else None)
        assert abs(r['observed_until_s']-last*.002)<=1e-10 and abs(r['observed_horizon_s']-(last-s)*.002)<=1e-10
        loc=[None if y==301 else y for y in near[k-5]];assert loc==h['first_below_steps']
        e=min(filter(None,loc+[h['hit_step']]),default=None)
        assert r['event_time_s']==None if not e else abs(r['event_time_s']-e*.002)<1e-10
        ge=max(ge,abs(mins[k-5][0]-r['front_clearance_m']),abs(mins[k-5][1]-r['rear_clearance_m']))
        re=max(re,abs(returns[k-5]-w['rtg']))
        ids.append([d[k]['observation_hash'],d[k]['action_hash'],code])
    assert ge<=1e-10 and re<=1e-8
    alarm=[]
    for i,e in enumerate(ev):
        k=next((k for k,m in enumerate(marks,5) if m[i]=='1'),None)
        alarm.append([k,e-100*k,j-100*k,n>=100*k+300] if k else None)
    role='none' if not j else 'both' if first[0]==first[1] else ('front' if j==first[0] else 'rear')
    return dict(first=ev,n=n,end=end,initial=role,prior=bool(j and j<=500),marks=marks,warning=alarm,
          reason=why(j,c),pre=''.join(flag(e,400,n) for e in ev),G=returns[0],closing=v,
          action=u[5],query=q[5],history=d[5]['observation_hash'],prefix=x.digest([u[:5],q[:6]])),z[:6],ids,[err,ge,re]
def stats(rows):
    c=Counter();origins=defaultdict(set)
    for key,r in rows.items():
        c['n']+=1;c['steps']+=r['n'];c['windows']+=len(r['marks']);c[r['reason']]+=1;c['first_'+r['initial']]+=1
        c[r['initial']+'_to_'+r['end']]+=1;c['prior']+=int(r['prior'])
        c['end_'+r['end']]+=1;origins[r['end']].add(key[:-3])
        for i,f in enumerate('FRJC'):
            if r['first'][i]:c[f]+=1
            elif r['n']<900:c[f+'_censored']+=1
            for m in r['marks']:c[f+'_'+m[i]]+=1
            w=r['warning'][i]
            if w:
                for tag,yes in [('seen',True),('own',w[1]>=100),('joint',w[2]>=100),('late',0<w[2]<100),('past',w[2]<=0)]:
                    if yes:
                        c[f+'_'+tag]+=1
                        if w[3]:c[f+'_'+tag+'_full']+=1
    for k,v in origins.items():c[k+'_starts']=len(v)
    return dict(c)
def pairs(group):
    a=Counter();out={}
    for i,j in combinations(range(9),2):
        x1,x2=group[i],group[j];v=[int(x1['marks'][0][3]!=x2['marks'][0][3]),int(x1['marks'][0][2]!=x2['marks'][0][2]),
                int(bool(x1['first'][3])!=bool(x2['first'][3])),int(bool(x1['first'][2])!=bool(x2['first'][2]))]
        info=None
        if v[2]:
            hit,clean=(x1,x2) if x1['first'][3] else (x2,x1)
            h=hit['first'][2];u=clean['first'][2] or 901
            info=[hit['end'],u==901,sign(int(h<=800)-int(u<=800)),sign(u-h),sign(clean['G']-hit['G']),600<=min(u,h) and max(u,h)<=800]
        out[str(i)+str(j)]=[v,info]
    return out
def aggregate_pairs(table,ids):
    z=Counter()
    for row in table.values():
        seen=set();z['starts']+=1
        for key,(flags,info) in row.items():
            if not set(key)<=set(ids):continue
            z['pairs']+=1
            for tag,b in zip(['C800','J800','C900','safe900'],flags):
                if b:z[tag]+=1;seen.add(tag)
            if info:
                who,safe,early,delay,G,restricted=info;z[who]+=1
                if safe:z[who+'_safe']+=1;seen.add(who+'_safe')
                for tag,val in zip(['early','delay','G'],[early,delay,G]):
                    z[tag+str(val)]+=1
                    if restricted:z['restricted_'+tag+str(val)]+=1
        for tag in seen:z[tag+'_starts']+=1
    return dict(z)
def compare(a,b,u,v):
    delta=(u!=v)
    return dict(frame=bool(delta[-1].any()),history=bool(delta.any()),nonrange=bool(delta[:,48:].any()),
        action=a['action']!=b['action'],query=a['query']!=b['query'],
        rear=(a['end']=='rear' and a['n']<=800)!=(b['end']=='rear' and b['n']<=800),
        joint=a['marks'][0][2]!=b['marks'][0][2],closing=None if None in (a['closing'],b['closing']) else b['closing']-a['closing'])
def speedstats(tab):
    out={}
    for k,s in [('rear','V1'),('front','V2')]:
        rows={q:v for q,v in tab.items() if s in q};z=Counter(n=len(rows))
        for name,v in rows.items():
            if name.endswith('B0'):
                z['families']+=1;z['signal_'+('miss' if v['closing']==None else str(sign(v['closing'])))]+=1
            for f in ('all','rear','joint'):
                if f!='all' and not v[f]:continue
                for tag in [f]+([f+'_fixed'] if not v['action'] else []):
                    z[tag]+=1
                    for h in ['frame','history','nonrange','query']:z[tag+'_'+h]+=int(v[h])
        out[k]=dict(z)
    return out
def primary(g,stack):
    assert set(O.iterdir())=={REG};reg=x.read(REG)
    from t1098_fit import Device
    from t1093_gpu import smi
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    tests=synthetic();dev=Device(g);assert dev.gpu;stack.enter_context(dev.t.inference_mode())
    cards=x.read(S/'REGISTRATION.json')['cards'];tra={};z={};seen={};groups=defaultdict(dict);errors=[0.]*3
    for key,path in reg['paths'].items():
        check(g);dev.check();name=key[:-3];b=int(key[-1]);card=cards[name];assert card['split']=='TRAIN'
        r,z[key],ids,err=read(dev,x.ROOT/path,reg['actor']);tra[key]=r;errors=list(map(max,errors,err))
        for oh,ah,m in ids:
            assert (oh,ah) not in seen,(key,oh,ah)
            seen[oh,ah]=m
        for tag in ['all',r['end'],name[-2:],card['layout'],'edge' if card['edge'] else 'ordinary','B0' if not b else 'wide' if b<=4 else 'local']:
            groups[tag][key]=r
    pre=Counter();pt={};speeds={}
    for name in sorted({k[:-3] for k in tra}):
        check(g);dev.check()
        keys=[name+'-B'+str(i) for i in range(9)];rs=[tra[k] for k in keys]
        assert len({r['history'] for r in rs})==len({r['prefix'] for r in rs})==1 and len({r['closing'] for r in rs})==1
        assert len({tuple(r['action']) for r in rs})==9
        for i,f in enumerate('FRJC'):
            if {'0','1'}<={r['pre'][i] for r in rs}:pre['mixed4_'+f]+=1
        if rs[0]['end']=='rear':
            pre['B0_rear']+=1
            for v in rs[1:]:pre['alternative_'+(v['end'] if v['end']!='timeout' else 'breach' if v['first'][2] else 'safe')]+=1
        pt[name]=pairs(rs)
        if not name.endswith('V0'):
            for key in keys:
                base=name[:-1]+'0'+key[-3:]
                speeds[key]=compare(tra[base],tra[key],z[base],z[key])
    profiles={k:stats(v) for k,v in groups.items()};actions={k:aggregate_pairs(pt,v) for k,v in [('all','012345678'),('wide','01234'),('local','05678')]}
    sp=speedstats(speeds);a=actions['all'];rear=profiles['rear'];c=profiles['all']
    assert len(seen)==c['windows']==2214 and len(tra)==648 and c['steps']<=583200 and a['pairs']==2592 and len(speeds)==360
    assert rear['n']==230 and c['end_front']==72 and c['end_timeout']==346
    gates={f:rear.get(f,0)==230 for f in ('C_joint','C_joint_full','J_joint','J_joint_full')}
    gates.update({tag:bool(a.get('C900')) and a.get(tag+'1',0)==a.get('C900') for tag in ('early','delay','G')})
    gates.update(rear_safe=a.get('rear_safe',0)>0,order=sp['rear'].get('signal_1',0)==32,control=sp['front'].get('signal_0',0)==8)
    x.write(O/'CASES.json',dict(trajectories=tra,action_pairs=pt,speed_pairs=speeds))
    x.write(O/'RESULT.json',dict(status='COMPUTED',reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),
        tests=tests,unique=len(seen),errors=errors,profiles=profiles,actions=actions,speeds=sp,prefix=pre,gates=gates,device=dev.summary(),**x.identity(),**BASE))
    print('primary',c['steps'],c['windows'],gates)
if __name__=='__main__':run(primary)

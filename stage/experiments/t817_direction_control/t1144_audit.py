"""CPU reconstruction from recorded surface distances, native contacts and component rewards."""
from t1144_io import x,O,R,S,REG,get,run,check,BASE,retired
from collections import defaultdict,Counter
import hashlib,json,gzip,math,struct
def hashvalue(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()).hexdigest()
def train(name):
    return int(hashlib.sha256(('T1091-R1-layout-split-v1|'+name).encode()).hexdigest(),16)%100<60
def corner(i):
    return list(struct.unpack('ff',struct.pack('ff',.16 if i<3 else .76,.07 if i%2 else -.90)))
def reference(g):
    rows=defaultdict(list);n=0
    with (S/'manifest.jsonl').open() as file:
        for j,line in enumerate(file,1):
            if '"split":"TRAIN"' not in line:continue
            z=json.loads(line);n+=1;f=z['layout_family_id']
            assert train(f) and z['split']=='TRAIN' and z['eligible_regression']==z['label']['full']
            if z['label']['observed_steps']==300:
                assert z['label']['full'] and z['decision_index']>=5
                rows[tuple(z['action_normalized'])].append((f,z['observation_hash'],z['decision_index']))
    assert (j,n,len(rows),sum(len(s) for s in rows.values()))==(4437,2214,677,709)
    radius=sorted(min(math.hypot(a-c,b-d) for c,d in rows if (a,b)!=(c,d)) for a,b in rows)[643]
    assert abs(radius-.0618029965255788)<1e-12
    check(g);return rows,radius
def nearest(action,trace,k,rows):
    d={p:math.dist(p,action) for p in rows}
    near=[row for p in rows if d[p]<=.0618029965255788 for row in rows[p]]
    hit=[(f,h) for f,h,j in near if j==k]
    return dict(minimum=min(d.values()),same_min=min((v for p,v in d.items() if any(j==k for f,h,j in rows[p])),default=None),
       global_n=len(near),same_n=len(hit),exact_n=sum(h==trace for f,h in hit),families=sorted(set(f for f,h in hit)),indices=sorted(set(j for f,h,j in near)))
def sweep(events):
    count=0;last=0.
    for v in sorted(events):
        if last<v and count==0:return False
        last=v;count+=events[v]
    return last==1. and count==0
def segment(left,right,k,rows,r=.0618029965255788):
    u,v=left;dx=right[0]-u;dy=right[1]-v
    A=dx*dx+dy*dy;assert A>0
    events=[Counter(),Counter()]
    for (a,b),items in rows.items():
        B=2*((u-a)*dx+(v-b)*dy);C=(u-a)**2+(v-b)**2-r*r
        disc=B*B-4*A*C
        if disc<0:continue
        span=math.sqrt(disc)
        lo=max(0.,(-B-span)/(2*A));hi=min(1.,(-B+span)/(2*A))
        if lo>hi:continue
        events[0][lo]+=1;events[0][hi]-=1
        if any(s==k for f,h,s in items):events[1][lo]+=1;events[1][hi]-=1
    return list(map(sweep,events))
def tests():
    z=[('f','h',6)]
    assert segment((0,0),(1,0),6,{(.5,.5):z},.5)==[False,False]
    assert segment((0,0),(1,0),6,{(0,0):z,(1,0):z},.5)==[True,True]
    assert segment((0,0),(1,0),6,{(0,0):z,(1,0):z},.25)==[False,False]
    assert [d>=100 for d in [99,100]]==[False,True] and min(.05,.06)>=.05
    assert [n<=300 for n in [300,301]]==[True,False] and not 299>=300
def reconstruct(folder,tag,name,b,actor,source):
    done=json.loads((folder/'DONE.json').read_bytes());k=int(tag[-1]);dlist=[]
    assert [done['actor_sha'],done['b'],done['name']]==[actor,b,name]
    for i,s in enumerate((folder/'decisions.jsonl').read_text().splitlines()):
        d=json.loads(s);fr=d['frame'];a=d['command']['a']
        assert d['k']==i and fr['step']==100*i and len(fr['packet'])==120
        if tag=='F6' and i in range(1,6):assert a==corner(4) and d['command']['source']=='fixed'
        elif i==k and b:assert a==corner(b) and d['command']['source']=='fixed'
        else:assert a==d['query'] and d['command']['source']=='frozen'
        if i:
            assert fr['previous']==dlist[-1]['command']['a'] and d['action_hash']==hashvalue(a)
            assert d['observation_hash']==hashvalue([z['frame']['packet'] for z in dlist[-5:]]+[fr['packet']])
        dlist.append(d)
    ticks=hashlib.sha256();clock=0.;times=[];prefix={};cost=[];below=[[],[]];gap=[[],[]]
    with gzip.open(folder/'ticks.jsonl.gz') as f:
        for n,line in enumerate(f,1):
            ticks.update(line)
            if n in [k*100,500]:prefix[n//100]=ticks.hexdigest()
            z=json.loads(line);clock=max(clock,abs(z['time']-n/500));times.append(z['time'])
            assert z['step']==n and z['entered']==dlist[(n-1)//100]['command']['a']
            assert bool(z['flags'][0])==bool(z['contact']) and (n==done['steps'] or (not z['contact'] and z['status']=='running'))
            for j in range(2):
                dist=0. if 'real_circle_obs_'+str(j) in z['contact'] else z['surface'][j]
                assert math.isfinite(dist) and dist==z['gap'][j];gap[j].append(dist)
                if dist<.05:below[j].append(n)
            cost.append(math.fsum(z['terms']))
            assert abs(cost[-1]-z['reward'])<=1e-10
    assert clock<=1e-10 and n==done['steps']<=1800 and len(dlist)==(n-1)//100+1
    assert done['status']==z['status'] and len(done['rows'])==len(dlist)-1
    for i,v in enumerate(dlist):
        assert v['frame']['time']==(times[i*100-1] if i else 0.)
    if z['contact']:
        assert done['status']=='collision' and z['contact'] in [['real_circle_obs_0'],['real_circle_obs_1']]
        end='rear' if z['contact'][0].endswith('1') else 'front'
    else:assert n==1800 and done['status']=='timeout';end='timeout'
    initial=[arr[0] if arr else None for arr in below]
    first=min(below[0]+below[1],default=1801)
    def signature(j):
        return hashvalue([prefix[j],dlist[:j],dlist[j]['frame'],dlist[j]['query']])
    def at(j):
        start=j*100;last=min(start+300,n);amount=last-start
        rec=done['rows'][j-1];hz=rec['horizons'][2];y=rec['r1']
        assert rec['k']==j and rec['step']==start and rec['time']==times[start-1]
        hit=1 if last==n and z['contact'] else 0 if amount==300 else None
        previous=[any(i<=start for i in arr) for arr in below]
        events=[next((i-start for i in arr if start<i<=last),None) for arr in below]
        assert hz['first_below_steps']==events and hz['prior_below']==previous
        assert hz['n']==amount==y['observed_steps'] and y['eligible_brier']==y['eligible_regression']==y['window_complete']==hz['full']==(amount==300)
        assert hz['y']==y['y_collision']==hit and hz['cause']==(end if hit==1 else None)
        assert all(abs(min(gap[i][start:last])-y[who+'_clearance_m'])<=1e-10 for i,who in enumerate(['front','rear']))
        G=math.fsum(cost[start:]);assert abs(G-rec['rtg'])<=1e-8
        d=dlist[j];a=d['command']['a'];trace=d['observation_hash']
        return dict(u=a,obs=trace,prefix=signature(j),first=initial,steps=n,end=end,
            prior_min=min(min(arr[:start]) for arr in gap),whole_min=[min(arr) for arr in gap],pass50=first==1801 and n==1800,
            lead=first-start if first<=1800 else None,early=first>=start+100,pre=not any(previous),full=amount==300,hit=hit,G=G,
            censored=[not arr and n<1800 for arr in below],window_unknown=[v is None and amount<300 for v in events],
            support=nearest(a,trace,j,source))
    eligible=dlist[5]['command']['a']==corner(4) and not any(u['command']['source']!='frozen' for u in dlist[6:])
    return at(k),at(5) if (tag,b)==('N6',0) else None,signature(5) if eligible else None,ticks.hexdigest(),clock,len(dlist)
def contrast(l,r,k,source):
    A=l['support'];B=r['support'];test=k==5
    if not test:assert l['prefix']==r['prefix'] and l['obs']==r['obs']
    flags=[l['u']!=r['u'],k!=4,l['prior_min']>=.05 and (test or r['prior_min']>=.05),
         (l['lead'] is None or l['lead']>=100) and (test or r['lead'] is None or r['lead']>=100),
         l['steps']>=(k+3)*100 and (test or r['steps']>=(k+3)*100),min(A['global_n'],B['global_n'])>0,min(A['same_n'],B['same_n'])>0]
    out=dict(line=segment(l['u'],r['u'],k,source),flags=flags,shared=not set(A['families']).isdisjoint(B['families']),exact=min(A['exact_n'],B['exact_n'])>0)
    if test:return out
    diff=l['G']-r['G'];free=(l['end']=='timeout',r['end']=='timeout')
    passed=l['pass50']-r['pass50']
    out.update(sign=0 if abs(diff)<=1e-10 else int(math.copysign(1,diff)),delta=diff,contact=free[0]-free[1],clear=passed,clear_free=passed if all(free) else 0)
    return out
def totals(arms,edges,matches):
    res={'matches':sum(len(a) for a in matches.values())};tally=Counter()
    for tag in ('N5','N4','N6','F6'):
        out={};groups={}
        for i in ([0,4] if tag=='N5' else [0,1,2,3,4]):
            batch={k:r for k,r in arms.items() if k[:2]==tag and k[-1]==str(i)}
            z=Counter();indices=set();after=Counter()
            for key,a in batch.items():
                info=a['support'];indices.update(info['indices'])
                z['same']+=bool(info['same_n']);z['covered']+=bool(info['global_n']);z['exact']+=bool(info['exact_n'])
                if tag=='N5' and i:continue
                z['pre']+=a['pre'];z['early']+=a['early'];z['full']+=a['full'];z['pass50']+=a['pass50']
                z['hit']+=a['hit']==1;z['short_hit']+=a['hit']==1 and not a['full']
                z['rear']+=a['end']=='rear';z['front']+=a['end']=='front'
                if i and arms[key[:-1]+'0']['end']=='rear':
                    after[a['end']]+=1;after['pass50']+=a['pass50']
                    if tag in ('N4','N6'):tally['rear']+=a['pass50']
            out[str(i)]={**z,'indices':sorted(indices)}
            if i and tag!='N5':out[str(i)]['from_rear']=dict(after)
        for kind in (['all'] if tag=='N5' else ['all','contact','clear','clear_free']):
            counts=dict(n=0,individual=[0]*7,funnel=[0]*7,global_line=0,same_line=0,shared=0,exact=0,joint_line=0,joint_exact=0)
            if kind!='all':counts.update(G=[0,0,0],joint_G=[0,0,0])
            for label,e in edges.items():
                if label[:2]!=tag or (kind!='all' and not e[kind]):continue
                valid=True;counts['n']+=1
                for j,flag in enumerate(e['flags']):
                    counts['individual'][j]+=flag;valid=valid and flag;counts['funnel'][j]+=valid
                counts['global_line']+=e['line'][0];counts['same_line']+=e['line'][1]
                counts['shared']+=e['shared'];counts['exact']+=e['exact']
                if valid:
                    counts['joint_line']+=e['line'][1];counts['joint_exact']+=e['exact'];tally[kind]+=1
                if kind!='all':
                    ix=1-e['sign']*e[kind];counts['G'][ix]+=1;counts['joint_G'][ix]+=valid
            groups[kind]=counts
        res[tag]=dict(arms=out,groups=groups)
    res['gates']=dict(joint=min(tally['contact'],tally['clear_free'])>0,rear=tally['rear']>0,N5=res['N5']['groups']['all']['funnel'][6]==32)
    return res
def verify_cases(a,b,key=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),key
        return max((verify_cases(v,b[k],key+'/'+k) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b),key
        return max((verify_cases(v,w,key) for v,w in zip(a,b)),default=0.)
    if isinstance(a,float):
        error=abs(a-b);assert error<=(1e-8 if key.endswith(('/G','/delta')) else 1e-10),(key,a,b)
        return error
    assert a==b and type(a)==type(b),(key,a,b)
    return 0.
def audit(g,stack):
    start=O/'AUDIT_START.json';reg=get('REGISTRATION');retired(get('START'))
    assert not start.exists() and not (O/'INDEPENDENT.json').exists()
    x.write(start,dict(reg=x.sha(REG),cases=x.sha(O/'CASES.json'),result=x.sha(O/'RESULT.json'),**BASE,**x.identity()))
    tests();source,radius=reference(g)
    arms={};edges={};matches={};clock=0.;steps=frames=0
    names=sorted(x.read(R/'t1109_fork/REGISTRATION.json')['cards'])
    assert len(names)==32
    for i,name in enumerate(names):
        if i%8==0:print('audit cards',i,'of 32')
        possible=[];identical=[]
        for tag,path in [('N4','t1111_early'),('F6','t1109_fork'),('N6','t1110_natural')]:
            folder=R/path/'physical'/('slot'+str(i%16));root=tag+':'+name
            for b in range(5):
                check(g);ref=folder/(name+'-B'+str(b));key=root+'-B'+str(b)
                assert str((ref/'decisions.jsonl').relative_to(x.ROOT))==reg['paths'][key]
                row,extra,match,digest,delta,m=reconstruct(ref,tag,name,b,reg['actor'],source);arms[key]=row
                frames+=m;steps+=row['steps'];clock=max(clock,delta)
                if tag.startswith('N') and not b:identical.append(digest)
                if match:possible.append((match,key))
                if extra:
                    arms['N5:'+name+'-B0']=extra
                    arms['N5:'+name+'-B4']=dict(u=corner(4),obs=extra['obs'],support=nearest(corner(4),extra['obs'],5,source))
            for b in range(1,5):
                for j in range(b):edges[root+':'+str(j)+str(b)]=contrast(arms[root+'-B'+str(j)],arms[root+'-B'+str(b)],int(tag[1]),source)
        assert len(set(identical))==1
        key='N5:'+name;rec=arms[key+'-B0'];matches[name]=sorted(v for code,v in possible if code==rec['prefix'])
        edges[key+':04']=contrast(rec,arms[key+'-B4'],5,source)
    counts=totals(arms,edges,matches)
    assert (len(arms),len(edges),steps,frames)==(544,992,669350,6792)
    check(g);primary=get('RESULT');retired(primary)
    assert primary['reg']==x.sha(REG) and primary['cases']==x.sha(O/'CASES.json')==get('AUDIT_START')['cases']
    assert x.sha(O/'RESULT.json')==get('AUDIT_START')['result'] and primary['lines']==steps and primary['frames']==frames
    err=verify_cases(dict(arms=arms,pairs=edges,alternatives=matches),get('CASES'))
    assert counts==primary['summary'] and abs(radius-primary['loo'])<=1e-12
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',summary=counts,case_error=err,clock_error=clock,
        lines=steps,frames=frames,loo=radius,start=x.sha(start),resources=g.stats(),**BASE,**x.identity()))
    print('audited',counts['gates'],err,x.sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)

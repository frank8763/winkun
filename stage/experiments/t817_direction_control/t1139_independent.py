"""T1139 CPU audit. No primary metric code or paths. Build the comparison before consulting either output."""
import json,hashlib,gzip,math
from collections import Counter,defaultdict
from t1139_io import x,O,H,T,R,REG,BASE,get,retired,run,check
def code(e,k,n):
    horizon=(k+3)*100
    if e and e<=horizon:return 'P' if e<=k*100 else '1'
    return '?' if horizon>n else '0'
def reason(j,c,start):
    if c is None:return None
    lo=c-300;hi=j-100
    if lo>hi:return 'lag'
    if not any(t%100==0 for t in range(lo,hi+1)):return 'grid'
    if not any(t>=start*100 and t%100==0 for t in range(lo,hi+1)):return 'start'
    return 'timely'
def test():
    assert ''.join(code(e,6,900) for e in [600,601,699,700,899,900,901])=='P111110'
    assert (code(898,6,898),code(None,6,898),code(None,6,900))==('1','?','0')
    assert [reason(800,n,7) for n in (1000,1001)]==['timely','lag']
    assert reason(810,1007,7)=='grid' and reason(799,900,7)=='start'
    assert [j for j in (.05,.04999) if j<.05]==[.04999]
    return 15
def digest(data):
    return hashlib.sha256(json.dumps(data,separators=(',',':'),sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(folder,actor):
    done=json.loads((folder/'DONE.json').read_bytes());assert done['actor_sha']==actor
    events=[[],[]];clocks=[];gaps=[];terr=0.;gerr=0.;contact=None
    with gzip.open(folder/'ticks.jsonl.gz') as f:
        for i,line in enumerate(f,1):
            v=json.loads(line)
            assert v['step']==i and (i==done['steps'] or v['status']=='running')
            terr=max(terr,abs(v['time']-i/500));clocks.append(v['time'])
            assert bool(v['flags'][0])==bool(v['contact'])==(v['status']=='collision')
            ds=[]
            for j in (0,1):
                val=0. if 'real_circle_obs_'+str(j) in v['contact'] else v['surface'][j]
                assert val==v['gap'][j] and math.isfinite(val)
                if val<.05:events[j].append(i)
                ds.append(val)
            gaps.append(ds)
    n=len(gaps);assert n==done['steps']<=1800 and done['status']==v['status'] and terr<=1e-10
    contact=n if v['flags'][0] else None
    end='front' if v['contact']==['real_circle_obs_0'] else 'rear' if v['contact']==['real_circle_obs_1'] else v['status']
    first=[min(s,default=None) for s in events]+[min(events[0]+events[1],default=None),contact]
    assert not contact or end in ('front','rear')
    packets=[];z=[];q=[];u=[];labels=[]
    with (folder/'decisions.jsonl').open() as f:
        for k,line in enumerate(f):
            d=json.loads(line);fr=d['frame'];s=k*100
            assert d['k']==k and fr['step']==s<n and fr['time']==(clocks[s-1] if s else 0.)
            raw=fr['packet'];assert len(raw)==120
            packets.append(raw);z.append(tuple(1.-a for a in raw[:48])+tuple(raw[48:57]+raw[117:119]))
            q.append(d['query']);u.append(d['command']['a'])
            if not k:continue
            assert fr['previous']==u[k-1] and all(math.isclose(raw[117+j],u[k-1][j],abs_tol=1e-7,rel_tol=0) for j in [0,1])
            assert d['observation_hash']==digest(packets[-6:]) and d['action_hash']==digest(u[-1])
            w=done['rows'][k-1];r=w['r1'];a=w['horizons'][-1];last=min(s+300,n)
            assert w['k']==k and w['time']==fr['time'] and w['step']==s
            hit=bool(contact and n<=s+300);length=last-s;full=length==300
            future=[next((j-s for j in arr if s<j<=last),None) for arr in events]
            past=[any(j<=s for j in arr) for arr in events]
            y=int(hit) if full or hit else None
            assert a['prior_below']==past and a['first_below_steps']==future and a['h']==300
            assert a['cause']==(end if hit else None) and a['hit_step']==(length if hit else None)
            assert a['y']==r['y_collision']==y and a['n']==r['observed_steps']==length
            assert a['full']==r['eligible_regression']==r['eligible_brier']==r['window_complete']==full
            assert a['censored']==(v['status'] if y is None else None) and (a['censored'] or 'none')==r['censoring_reason']
            assert r['terminal_status']==('window_complete' if last<n else v['status']) and r['collision']==hit
            assert r['observed_until_s']==clocks[last-1] and abs(r['observed_horizon_s']-length/500)<1e-10
            et=[t for t in future if t]+([length] if hit else [])
            if et:assert abs(r['event_time_s']-min(et)/500)<=1e-10
            else:assert r['event_time_s'] is None
            for col,name in enumerate(('front','rear')):
                gerr=max(gerr,abs(min(p[col] for p in gaps[s:last])-r[name+'_clearance_m']))
            labels.append(''.join(code(e,k,n) for e in first))
    assert len(labels)==(n-1)//100==len(done['rows']) and gerr<=1e-10
    alarms={};j=first[2]
    for a in [5,6,7]:
        out=[]
        for e in first:
            if not e or e<=a*100:out.append(None);continue
            k=max(a,math.ceil((e-300)/100))
            assert k<len(z) and 0<e-100*k<=300
            out.append([k,e-k*100,j-k*100,100*(k+3)<=n])
        alarms[str(a)]=[out,reason(j,contact,a)]
    return dict(n=n,end=end,first=first,marks=labels,alarms=alarms),(z,q,u),terr,gerr
def features(l,r,k):
    a,b=l[0][:k+1],r[0][:k+1]
    return [a[-1][:48]!=b[-1][:48],a[-1][48:-2]!=b[-1][48:-2],a[-1][-2:]!=b[-1][-2:],
            a[-6:]!=b[-6:],a!=b,any(i[48:]!=j[48:] for i,j in zip(a,b)),l[1][k]!=r[1][k],l[2][k]!=r[2][k]]
def compare(l,r,obs1,obs2,mode):
    a,b=l['first'],r['first'];m=min(l['n'],r['n']);d={}
    if mode:
        assert all(obs1[j][:6]==obs2[j][:6] for j in range(3)) and obs1[0][6]==obs2[0][6] and obs1[1][6]==obs2[1][6]
        assert obs1[2][6][0]!=obs2[2][6][0] and obs1[2][6][1]==obs2[2][6][1]
        assert m>=700 and all(j is None or j>500 for j in a+b)
        d['same5']=[j for j in range(4) if ((a[j] or 9999)<=800 and r['n']>=800 and (b[j] or 9999)>800) or ((b[j] or 9999)<=800 and l['n']>=800 and (a[j] or 9999)>800)]
        d['k7']=features(obs1,obs2,7) if m>700 else None
    for col in ([2] if mode else [2,1]):
        valid=[]
        for t in range(600,m-299,100):
            if any(v[2] and v[2]<=t for v in [a,b]):continue
            lx=(a[col] or 9999)<=t+300;rx=(b[col] or 9999)<=t+300
            if lx!=rx and (a if lx else b)[2]>=t+100:
                valid.append([t//100,1 if lx else -1,features(obs1,obs2,t//100)])
        for lower in [6,7]:
            d[('J' if col==2 else 'R')+str(lower)]=next((v for v in valid if v[0]>=lower),None)
    return d
def profiles(data,groups):
    results={}
    for label,ids in groups.items():
        z=Counter()
        for id in ids:
            w=data[id];n=w['n'];ev=w['first'];j=ev[2]
            z['n']+=1;z['steps']+=n;z['windows']+=(n-1)//100
            z['no_contact_breach']+=int(j!=None and ev[3]==None)
            for i,f in enumerate('FRJC'):
                e=ev[i]
                if e:z[f]+=1
                elif n!=1800:z[f+'_short_absent']+=1
                for r in w['marks']:z[f+'_'+r[i]]+=1
                if not e:continue
                for k in (5,6,7):
                    p=str(k)+f+'_'
                    if i==3:z[str(k)+'_'+reason(j,e,k)]+=1
                    times=[a for a in range(k*100,n,100) if a<e<=a+300]
                    if not times:continue
                    t=min(times);stats=['seen','joint' if t+100<=j else 'past' if t>=j else 'late']
                    if t+100<=e:stats.append('own')
                    for flag in stats:
                        z[p+flag]+=1
                        if t+300<=n:z[p+flag+'_full']+=1
        results[label]=dict(z)
    return results
def contrasts(rows,truth):
    result={'n':len(rows)};tags=['range','self','prev','six','history','nonrange','query','cmd']
    if truth:
        for i,f in enumerate('FRJC'):result['alias5_'+f]=sum(i in v['same5'] for v in rows.values())
        for j,t in enumerate(tags):result['k7_'+t]=sum(v['k7'][j] for v in rows.values() if v['k7'])
    for typ in (('J6','J7') if truth else ('J6','J7','R6','R7')):
        found={k:v[typ] for k,v in rows.items() if v[typ]}
        result[typ]=len(found)
        for j,t in enumerate(tags):result[typ+'_'+t]=sum(v[2][j] for v in found.values())
        result[typ+'_frame']=sum(any(v[2][:3]) for v in found.values())
        for t in range(6,16):result[typ+'_at'+str(t)]=sum(v[0]==t for v in found.values())
        if truth:
            c=Counter()
            for k,value in truth.items():
                sign=found[k][1] if k in found else 0
                if sign==value:tag='correct' if value else 'stable'
                else:tag='miss' if sign==0 else 'reverse' if value else 'false'
                c[typ+'_'+tag]+=1
            result.update(c)
    return result
def audit(g,stack):
    assert not (O/'AUDIT_START.json').exists();retired(get('START'))
    x.write(O/'AUDIT_START.json',dict(reg=x.sha(REG),result=x.sha(O/'RESULT.json'),cases=x.sha(O/'CASES.json'),**x.identity(),**BASE))
    tests=test();src=x.read(T/'REGISTRATION.json');cards=src['cards'];orig=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    natural=x.read(T/'analysis/CASES.json');groups=defaultdict(list);truth={};data={};obs={};pairs={};speeds={};dt=err=0.
    for i,root in enumerate(sorted(orig)):
        for suffix in ['_O','_M']:
            name=root+suffix;card=cards[name];slot='physical/slot'+str(i%16)
            assert orig[root]==cards[root+'_O'] and card['layout']==orig[root]['layout']
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+card['layout']).encode()).hexdigest(),16)%100<60
            for arm,num in [('L',1),('R',2)]:
                key=name+':'+arm;ep=name+'-B'+str(num);ids=[key+'/B',key+'/H']
                before=R/'t1109_fork'/slot/(root+'-B0') if suffix=='_O' and arm=='L' else T/slot/ep
                for id,folder in zip(ids,[before,H/slot/ep]):
                    check(g)
                    data[id],obs[id],a,b=read(folder,src['actor_sha']);dt=max(dt,a);err=max(err,b)
                l,r=ids;fl,fr=[data[id]['n']==1800 and data[id]['first'][2]==None and data[id]['end'] in ('timeout','arrival') for id in ids]
                truth[key]=int(fr)-int(fl)
                for id in ids:
                    br=id[-1];labs=['all',br,br+arm,br+suffix[-1],br+card['group'],br+'V'+str(card['speed']),br+card['layout'][6:]]
                    if card['group']=='narrow' and natural[name]['N']['contact']==['real_circle_obs_1']:labs.append(br+'narrow_rear')
                    if data[r]['first'][3] and not data[l]['first'][3]:labs.append(br+'added')
                    if fl!=fr:labs.append(br+'flip')
                    for label in labs:groups[label].append(id)
                pairs[key]=compare(data[l],data[r],obs[l],obs[r],True)
    assert Counter(truth.values())=={0:122,1:4,-1:2}
    for k in data:
        if '-V1_' in k:
            a=k.replace('-V1_','-V0_')
            speeds[a]=compare(data[a],data[k],obs[a],obs[k],False)
    expected=dict(trajectories=data,branch=pairs,speed=speeds)
    assert expected==get('CASES')
    ps=profiles(data,groups);cs=dict(branch=contrasts(pairs,truth),speed=contrasts(speeds,None))
    val=get('RESULT');retired(val)
    assert ps==val['profiles'] and all(Counter(v)==Counter(val['contrasts'][k]) for k,v in cs.items())
    z=ps['all'];assert len(pairs)==len(speeds)==128 and z['n']==256 and z['steps']<=460800 and z['windows']<=4352
    assert ps['Hadded']['n']==9 and ps['Hnarrow_rear']['n']==30 and ps['Hflip']['n']==6
    gates={}
    for i,f in [(2,'J'),(3,'C')]:
        for mode in ['','_full']:
            gates[f+mode]=all(any(t+100<=v['first'][2] and t<v['first'][i]<=t+300 and (not mode or t+300<=v['n'])
                   for t in range(600,v['n'],100)) for v in data.values() if v['first'][i])
    for m in ['J6','J7']:gates[m+'_pairs']=all((v[m][1] if v[m] else 0)==truth[k] for k,v in pairs.items())
    assert gates==val['gates'] and all(z.get(str(k)+'_timely',0)==z.get(str(k)+'C_joint',0) for k in (5,6,7))
    a=get('AUDIT_START')
    assert a['cases']==val['cases']==x.sha(O/'CASES.json') and a['result']==x.sha(O/'RESULT.json')
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',start=x.sha(O/'AUDIT_START.json'),tests=tests,
         profiles=ps,contrasts=cs,gates=gates,clock_error=dt,gap_error=err,resources=g.stats(),**x.identity(),**BASE))
    print('checked',z['steps'],z['windows'],len(ps),gates)
if __name__=='__main__':run(audit)

"""T1138 independent scalar path. Derive slots, roles and gaps without the primary code."""
import hashlib,gzip,math,json,statistics
from collections import defaultdict
from t1138_io import x,O,H,R,T,BASE,REG,run,check,get,retired
def detect(lines,j):
    return next((k for k,v in enumerate(lines,601) if v[j]<.05),None)
def tag(t):return 'unseen' if not t else ['pulse','feedback','late'][int(t>700)+int(t>900)]
def verdict(at,cut,last):
    if at and at<=cut:return 1
    if last>=cut:return 0
    return None
def test():
    assert detect([[.05,.06]]*99+[[.049,.07]],0)==700 and detect([[.05,.1]],0)==None
    assert [tag(x) for x in [700,701,900,901]]==['pulse','feedback','feedback','late']
    assert (verdict(None,900,899),verdict(899,900,899),verdict(None,700,700))==(None,1,0)
    return 9
def read(folder,m):
    sig=hashlib.sha256();rows=[];err=0.
    with gzip.open(folder/'ticks.jsonl.gz','rb') as f:
        for k in range(1,m+1):
            raw=next(f)
            if k<=600:sig.update(raw);continue
            r=json.loads(raw);assert r['step']==k
            err=max(err,abs(r['time']-k/500))
            assert abs(math.fsum(r['terms'])-r['reward'])<=1e-10
            gap=[0. if 'real_circle_obs_'+str(j) in r['contact'] else r['surface'][j] for j in range(2)]
            assert gap==r['gap'] and (r['status']=='collision')==bool(r['contact'])
            assert r['status']=='running' or k==m
            rows.append(gap+r['entered']+r['ctrl']+[r['reward'],r['terms'][6],int(r['status']=='collision')])
    assert err<=1e-10
    return rows,sig.hexdigest(),err
def full(done,case):
    assert done['steps']==case['steps'] and done['status']==('collision' if case['contact'] else case['end'])
    return done['steps']==1800 and not case['contact'] and min(case['mm'])>=50
def scalar(old,new,name,b,card,ref,sha):
    oldend=x.read(old/'DONE.json');newend=x.read(new/'DONE.json')
    assert oldend['actor_sha']==newend['actor_sha']==sha
    m=min(oldend['steps'],newend['steps'])
    assert m>=700 and m<=1800
    a,u,err1=read(old,m);z,v,err2=read(new,m)
    assert u==v
    assert all(q[2]>p[2] and q[3:6]==p[3:6] and q[6]>p[6] and q[7]>p[7] for p,q in zip(a[:100],z[:100]))
    seen=[];future=[];cross={};lead=[]
    for block,w in zip((a,z),('original','hold')):
        item=ref[w]
        t=[detect(block,i) for i in (0,1)]
        t.append(next((j for j,r in enumerate(block,601) if min(r[:2])<.05),None))
        t.append(next((j for j,r in enumerate(block,601) if r[10]),None))
        assert all((s==j if j and j<=m else s==None) for s,j in zip(t[:2],item['first']))
        seen.append(t)
        future.append([bool(j and m<j) for j in item['first']]+[bool(item['contact']) and m<item['steps']])
        lead.append([None if j==None else j*2-1400 for j in t])
        for j in filter(None,t):cross[str(j)]=[z[j-601][k]*1000-a[j-601][k]*1000 for k in (0,1)]
    intervals={}
    for key,lo,hi in [('pulse',601,700),('feedback',701,900),('late',901,1800),('window',601,900),('common',601,1800)]:
        hi=min(hi,m)
        if lo>hi:intervals[key]=None;continue
        l=a[lo-601:hi-600];r=z[lo-601:hi-600]
        def diff(i):return math.fsum(q[i] for q in r)-math.fsum(p[i] for p in l)
        mins=[[min(row[i] for row in side)*1000 for i in range(2)] for side in (l,r)]
        intervals[key]=dict(start=lo,last=hi,min_mm=mins,min_diff_mm=min(mins[1])-min(mins[0]),
             end_diff_mm=[1000*r[-1][i]-1000*l[-1][i] for i in range(2)],
             mean_action_ctrl_delta=[diff(i)/len(l) for i in range(2,8)],
             max_abs_ctrl_delta=[max(abs(q[i]-p[i]) for p,q in zip(l,r)) for i in range(4,8)],G=diff(8),proximity=diff(9))
    d=ref['delta']
    assert abs(intervals['common']['G']-d['common'])<=1e-8 and abs(intervals['common']['proximity']-d['common_terms'][6])<=1e-8
    assert abs(intervals['common']['G']+d['tail']-d['G'])<=1e-8
    windows={}
    for target,key in [(700,'pulse'),(900,'window'),(1800,'common')]:
        events=[[verdict(t,target,m) for t in side] for side in seen]
        def pref(i):
            p,q=events[0][i],events[1][i]
            if p==None or q==None:return None
            return 1 if p>q else -1 if p<q else 0
        val=intervals[key]['min_diff_mm']
        windows[key]=dict(event=events,safe_change=pref(2),contact_avoided=pref(3),margin_sign=0 if abs(val)<=1e-10 else (1 if val>0 else -1))
    return dict(m=m,first=seen,after_common=future,lead_ms=lead,at_event_diff_mm=cross,spans=intervals,windows=windows,
        side=name[-1],arm=b,width=card['group'],speed=card['speed'],natural_rear=ref['natural']['contact']==['real_circle_obs_1'],
        full_change=int(full(newend,ref['hold']))-int(full(oldend,ref['original'])),
        contact_avoided=int(oldend['status']=='collision')-int(newend['status']=='collision'),tail=d['tail'],G=d['G']),max(err1,err2)
def summarize(rows):
    out=defaultdict(int)
    def vote(k,val):
        out[k+str(0 if abs(val)<=1e-10 else 1 if val>0 else -1)]+=1
    for r in rows:
        out['n']+=1
        y=r['full_change'];c=r['contact_avoided']
        if y:
            out[{1:'gain',-1:'loss'}[y]]+=1;vote('total_G_',y*r['G'])
        if c:
            out[{-1:'additional',1:'removed'}[c]]+=1
            vote('total_G_contact_',c*r['G']);vote('common_G_contact_',c*r['spans']['common']['G'])
        for i,cols in enumerate(r['lead_ms']):
            for label,t in zip(['front','rear','joint','contact'],cols):
                root=('old_' if i==0 else 'hold_')+label+'_'
                out[root+('unseen' if t==None else 'pulse' if t<=0 else 'feedback' if t<=400 else 'late')]+=1
                if t!=None and t>=200:out[root+'at_least_200ms']+=1
        for w in ['pulse','window']:
            if y:
                v=r['spans'][w]
                for short,k in [('G','G'),('prox','proximity'),('margin','min_diff_mm')]:vote(w+'_'+short+'_',y*v[k])
            for typ,expected in [('safe_change',y),('contact_avoided',c)]:
                pred=r['windows'][w][typ]
                if pred==None:bucket='unknown'
                elif not expected:bucket='false' if pred else 'stable'
                elif not pred:bucket='missed'
                elif expected*pred<0:bucket='reverse'
                else:bucket='correct'
                out[w+'_'+typ+'_'+bucket]+=1
    return dict(out)
def compare(a,b):
    if type(a)==dict:
        assert set(a)==set(b),set(a)^set(b)
        return max((compare(v,b[k]) for k,v in a.items()),default=0.)
    if type(a)==list:
        assert len(a)==len(b)
        return max((compare(p,q) for p,q in zip(a,b)),default=0.)
    if type(a)==float:
        assert math.isfinite(b) and abs(a-b)<=1e-8,(a,b)
        return abs(a-b)
    assert type(a)==type(b) and a==b,(a,b)
    return 0.
def audit(g,stack):
    retired(get('START'));retired(get('RESULT'));assert not (O/'AUDIT_START.json').exists()
    x.write(O/'AUDIT_START.json',dict(reg=x.sha(REG),result=x.sha(O/'RESULT.json'),cases=x.sha(O/'CASES.json'),**x.identity(),**BASE))
    tests=test();cards=x.read(T/'REGISTRATION.json')['cards'];base=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    uid=x.read(T/'REGISTRATION.json')['actor_sha']
    ref=x.read(H/'analysis/CASES.json');data={};err=0.;lines=0
    for i,root in enumerate(sorted(base)):
        assert cards[root+'_O']==base[root]
        for suffix in ('_M','_O'):
            name=root+suffix;card=cards[name]
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+card['layout']).encode()).hexdigest(),16)%100<60
            for b,num in [('R',2),('L',1)]:
                check(g)
                d='physical/slot'+str(i%16);ep=name+'-B'+str(num);key=name+':'+b
                prior=(R/'t1109_fork'/d/(root+'-B0')) if suffix=='_O' and b=='L' else T/d/ep
                after=H/d/ep
                data[key],e=scalar(prior,after,name,b,card,ref[key],uid)
                err=max(err,e);lines+=data[key]['m']*2
    assert len(data)==128 and lines<=460800
    sets={'all':list(data.values())}
    for label in ['O','M','L','R','OL','OR','ML','MR']:
        sets[label]=[v for k,v in data.items() if label in k[-3::2]]
    for label in ['narrow','wide','V0','V1']+sorted({v['layout'][6:] for v in cards.values()}):
        sets[label]=[v for k,v in data.items() if label==v['width'] or label in k.split('_')[0].split('-')]
    for suffix in ('','L','R'):
        sets['narrow_rear'+('_'+suffix if suffix else '')]=[v for k,v in data.items() if v['natural_rear'] and v['width']=='narrow' and k.endswith(suffix)]
    sets['gains']=[v for v in sets['all'] if v['full_change']>0]
    sets['losses']=[v for v in sets['all'] if v['full_change']<0]
    sets['added']=[v for v in sets['all'] if v['contact_avoided']<0]
    profiles={k:summarize(v) for k,v in sets.items()}
    gates={w:all(v['windows'][w]['safe_change']==v['full_change'] for v in sets['all']) for w in ('pulse','window')}
    gates.update(four_lower_in_pulse=all(v['spans']['pulse']['G']< -1e-10 for v in sets['gains']),
        all_added_front_in_pulse=all(v['first'][1][0]!=None and v['first'][1][0]<=700 for v in sets['added']),
        all_added_front_one_packet=all(v['first'][1][0]!=None and v['first'][1][0]>=800 for v in sets['added']))
    result=get('RESULT')
    assert result['cases']==x.sha(O/'CASES.json') and result['lines']==lines and result['common']==lines//2-128*600
    ce=compare(data,get('CASES'));compare(profiles,result['profiles']);compare(gates,result['gates'])
    assert abs(result['clock_error']-err)<1e-10
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',lines=lines,common=lines//2-128*600,tests=tests,
        case_error=ce,clock_error=err,profiles=profiles,gates=gates,start=x.sha(O/'AUDIT_START.json'),resources=g.stats(),**x.identity(),**BASE))
    print('independent',ce,err,lines,gates)
if __name__=='__main__':run(audit)

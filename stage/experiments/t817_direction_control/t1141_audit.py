"""Independent T1141 audit. No imports from the reduction implementation."""
from t1141_io import x,R,T,H,O,REG,BASE,get,run,retired,check
from collections import Counter,defaultdict
import math,hashlib,json,gzip

def cmp(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys()^b.keys())
        return max((cmp(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((cmp(l,r) for l,r in zip(a,b)),default=0.)
    if isinstance(a,float):
        assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-8,(a,b)
        return abs(a-b)
    assert type(a)==type(b) and a==b,(a,b)
    return 0.

def votesign(a):return 0 if abs(a)<=1e-10 else 1 if a>0 else -1
def prefix(rows):
    for j,row in enumerate(rows[:300]):
        if min(row[:2])<.05:return j
    return 300 if len(rows)>=300 else None

def decode(folder,actor):
    done=x.read(folder/'DONE.json');assert done['actor_sha']==actor
    sig=hashlib.sha256();s=[];f=[None,None];clock=0.
    with gzip.open(folder/'ticks.jsonl.gz','rb') as src:
        for j,raw in enumerate(src,1):
            v=json.loads(raw);assert v['step']==j
            clock=max(clock,abs(v['time']-j/500))
            if j<done['steps']:assert v['status']=='running' and not v['contact']
            gap=[0. if 'real_circle_obs_'+str(i) in v['contact'] else v['surface'][i] for i in [0,1]]
            assert v['gap']==gap
            if j<=600:
                sig.update(raw);assert min(gap)>=.05
                continue
            if j==601:action=v['entered']
            for i,g in enumerate(gap):
                if g<.05 and f[i] is None:f[i]=j
            a=v['terms'];assert len(a)==10 and abs(math.fsum(a)-v['reward'])<=1e-10
            s.append(gap+[math.fsum(a),a[6]])
    assert clock<=1e-10 and j==done['steps'] and 700<=j<=1800
    assert done['status']==v['status'] and done['status'] in ('timeout','collision')
    hit=done['status']=='collision';assert hit==bool(v['contact'])
    mm=[min(row[i] for row in s) for i in (0,1)]
    at=[next(k for k,r in enumerate(s,601) if r[i]==mm[i]) for i in (0,1)]
    full=j==1800 and not hit and min(mm)>=.05
    return s,dict(end=j,contact=hit,first=f,at=at,minimum=[a*1000 for a in mm],full=full,U=prefix(s),
        complete=j>=900,G=math.fsum(q[2] for q in s),P=math.fsum(q[3] for q in s)),sig.digest(),action,clock

def overlap(sequences):
    cols={tag:[] for tag in 'FRJ'};m=min(map(len,sequences))
    for rows in zip(*sequences):
        cols['F'].append(max(q[0] for q in rows));cols['R'].append(max(q[1] for q in rows))
        cols['J'].append(max(min(q[:2]) for q in rows))
    ans={'end':m+600}
    for tag,col in cols.items():
        event=[j for j,gap in enumerate(col,601) if gap<.05]
        val=min(col);i=col.index(val)
        ans[tag]={'first':event[0] if event else None,'n':len(event),'min_mm':val*1000,
            'at':601+i,'need_mm':(0.05-val)*1000 if val<.05 else 0.,
            'gaps_mm':[[s[i][k]*1000 for k in (0,1)] for s in sequences]}
    return ans

def parts(a,b):
    by={k:[] for k in ('pre','front','rear','both','recovered')}
    seen=False
    for i,(l,r) in enumerate(zip(a,b)):
        front=l[0]<.05 or r[0]<.05;rear=l[1]<.05 or r[1]<.05
        if front or rear:
            seen=True
            tag='both' if front and rear else 'front' if front else 'rear'
        else:tag='recovered' if seen else 'pre'
        by[tag].append(i)
    def dif(indices,col):return math.fsum(b[j][col] for j in indices)-math.fsum(a[j][col] for j in indices)
    bins={tag:[len(idx),dif(idx,2),dif(idx,3)] for tag,idx in by.items()}
    start=min(len(a),len(b))
    tail=[len(b)-len(a)]+[math.fsum(r[col] for r in b[start:])-math.fsum(r[col] for r in a[start:]) for col in (2,3)]
    return bins,tail

def two(a,b,A,B):
    full=int(B['full'])-int(A['full']);clear=int(A['contact'])-int(B['contact'])
    bins,tail=parts(a,b)
    G=B['G']-A['G'];P=B['P']-A['P'];common=math.fsum(z[1] for z in bins.values())
    assert abs(G-common-tail[1])<1e-8 and abs(P-math.fsum(z[2] for z in bins.values())-tail[2])<1e-8
    stripped=G-P+tail[2]+math.fsum(bins[key][2] for key in ['front','rear','both'])
    order=full+clear;votes=[order*votesign(val) for val in [G,common,stripped]]
    u=binary=None
    if None not in [A['U'],B['U']]:
        u=votesign(B['U']-A['U'])
        binary=int(any(min(q[:2])<.05 for q in a[:300]))-int(any(min(q[:2])<.05 for q in b[:300]))
    return dict(full=full,clear=clear,u=u,binary=binary,bins=bins,tail=tail,G=G,P=P,votes=votes,common=overlap([a,b]))

def aggregate(rows):
    cards={};pairs={}
    groups={'all':list(rows)}
    for k,r in rows.items():
        w=r['width'];tag='rear' if r['N']=='rear' else 'other'
        for group in [k[-1],k[6:11],w,k.split('_')[0][-2:],w+'_'+tag,w+'_'+k[-1]+'_'+tag]:groups.setdefault(group,[]).append(k)
    for g,names in groups.items():
        items=[rows[k] for k in names];four=[r['four'] for r in items]
        d={'cards':len(items),'no_pass':sum(not r['passes'] for r in items),
           'short':sum(c['end']!=1800 for c in four),'no_pass_no_J':sum(not r['passes'] and not r['four']['J']['n'] for r in items),
           'split_only':sum(bool(c['J']['n']) and c['F']['n']+c['R']['n']==0 for c in four)}
        for role in 'FRJ':
            starts=[c[role]['first'] for c in four if c[role]['n']]
            d[role]=len(starts);d[role+'_window']=sum(j<901 for j in starts)
            d[role+'_feedback_short']=sum(j in range(701,800) for j in starts)
            d[role+'_pulse']=sum(j<701 for j in starts)
        cards[g]={k:v for k,v in d.items() if v}
    rows2=[r[d] for r in rows.values() for d in 'LR']
    arms=[a for r in rows.values() for a in r['arms'].values()]
    pairs['pairs']=len(rows2)
    pairs['unknown']=sum(r['u'] is None for r in rows2)
    pairs['changed']=sum(abs(r['full']) for r in rows2)
    pairs['U_correct']=sum(r['full']!=0 and r['full']==r['u'] for r in rows2)
    pairs['U_false']=sum(not r['full'] and r['u'] in [-1,1] for r in rows2)
    pairs['extra_false']=sum(not r['full'] and r['u'] in [-1,1] and r['binary']==0 for r in rows2)
    pairs['short_window']=sum(a['end']<900 for a in arms)
    pairs['short_positive']=sum(a['end']<900 and a['U'] is not None for a in arms)
    for role in 'FRJ':pairs['shared_'+role]=sum(bool(r['common'][role]['n']) for r in rows2)
    for tag,field in [('pass','full'),('contact','clear')]:
        sub=[r for r in rows2 if r[field]]
        assert len(sub)==(6 if field=='full' else 9)
        for i,col in enumerate(['G','common','subtract']):
            for n in (-1,0,1):pairs[tag+'_'+col+'_'+str(n)]=sum(v['votes'][i]==n for v in sub)
    test=[r['four']['F'] for r in rows.values() if r['width']=='narrow' and r['N']=='rear']
    assert len(test)==15
    gates=dict(front=all(v['n']>0 for v in test),front900=all((v['first'] or 1801)<=900 for v in test),
        U=all(r['u']==r['full'] for r in rows2),subtract=all(r['votes'][2]>0 for r in rows2 if r['full'] or r['clear']))
    return dict(cards=cards,pairs={k:v for k,v in pairs.items() if v},gates=gates)

def synthetic():
    a=[[.05,.05,0.,0.],[.03,.06,0.,0.],[.02,.08,0.,0.],[.07,.09,0.,0.]]
    b=[[.051,.052,0.,0.],[.08,.04,0.,0.],[.03,.07,0.,0.],[.08,.07,0.,0.],[.09,.07,2.,-1.]]
    ans=overlap([b,a]);bins,tail=parts(a,b)
    assert [ans[k]['first'] for k in 'JFR']==[602,603,None] and tail==[1,2.,-1.]
    assert [bins[k][0] for k in ['pre','both','front','recovered','rear']]==[1,1,1,1,0]
    assert prefix([a[0]]*299+[a[1]])==299 and prefix([a[0]]*300+[a[1]])==300
    assert prefix([a[0]]) is None and votesign(-1e-10)==0
    return 10

def audit(g,stack):
    retired(get('START'));retired(get('RESULT'));assert not (O/'AUDIT_START.json').exists()
    x.write(O/'AUDIT_START.json',dict(reg=x.sha(REG),result=x.sha(O/'RESULT.json'),cases=x.sha(O/'CASES.json'),**x.identity(),**BASE))
    tests=synthetic();cards=x.read(T/'REGISTRATION.json')['cards'];base=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    uid=x.read(T/'REGISTRATION.json')['actor_sha'];ref=x.read(H/'analysis/CASES.json');data={};err=0.;lines=ps=cs=0
    for i,root in enumerate(sorted(base)):
        for suffix in ('_M','_O'):
            name=root+suffix;card=cards[name]
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+card['layout']).encode()).hexdigest(),16)%100<60
            seq=[];arms={};z={}
            for b,num in [('L',1),('R',2)]:
                check(g)
                d='physical/slot'+str(i%16);ep=name+'-B'+str(num);key=name+':'+b
                prior=(R/'t1109_fork'/d/(root+'-B0')) if suffix=='_O' and b=='L' else T/d/ep
                after=H/d/ep
                aa,A,ah,ac,e1=decode(prior,uid);bb,B,bh,bc,e2=decode(after,uid)
                assert ah==bh and ac[0]<bc[0] and ac[1]==bc[1]
                err=max(err,e1,e2);lines+=len(aa)+len(bb)+1200
                seq.extend([aa,bb]);arms[b+'B']=A;arms[b+'H']=B
                z[b]=two(aa,bb,A,B);ps+=min(len(aa),len(bb))
            z.update(arms=arms,four=overlap(seq),passes=sum(q['full'] for q in arms.values()),
                width=card['group'],speed=card['speed'],N=ref[name+':L']['natural']['end'])
            cs+=min(map(len,seq));data[name]=z
    metrics=aggregate(data);v=get('RESULT')
    assert lines==v['lines']==368060 and cs==v['card_steps']<=76800 and ps==v['pair_steps']==103763
    assert v['cases']==x.sha(O/'CASES.json') and v['reg']==x.sha(REG)
    delta=cmp(data,get('CASES'));cmp(metrics,v['summary']);check(g)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',summary=metrics,tests=tests,
        clock_error=err,case_error=delta,lines=lines,pair_steps=ps,card_steps=cs,start=x.sha(O/'AUDIT_START.json'),resources=g.stats(),**BASE,**x.identity()))
    print('verified',lines,ps,cs,delta,err,metrics['gates'])
if __name__=='__main__':run(audit)

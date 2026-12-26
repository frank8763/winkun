"""T1143 independent CPU implementation. Reconstruct five histories, retained terms and order cycles."""
from t1143_io import x,R,O,T,W,H,get,rel,retired,run,check,BASE
import math,gzip,json,hashlib
from collections import Counter,defaultdict
from itertools import combinations
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),a.keys()^b.keys()
        return max([compare(v,b[k]) for k,v in a.items()]+[0.])
    if isinstance(a,list):
        assert len(a)==len(b)
        return max([compare(u,v) for u,v in zip(a,b)]+[0.])
    if isinstance(a,float):
        assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-8,(a,b)
        return abs(a-b)
    assert a==b and type(a)==type(b),(a,b)
    return 0.
def sg(y):return 0 if abs(y)<=1e-10 else (1 if y>0 else -1)
def decode(folder,actor):
    meta=x.read(folder/'DONE.json');assert meta['actor_sha']==actor
    prefix=[];seq=[];clock=0.;low=[math.inf,math.inf];first=[None,None];cleared=[];seen=False
    with gzip.open(folder/'ticks.jsonl.gz') as f:
        for k,line in enumerate(f,1):
            r=json.loads(line)
            assert r['step']==k;clock=max(clock,abs(r['time']-k/500))
            if k<=600:prefix.append(r)
            if k<meta['steps']:assert not any(r['flags']) and not r['contact']
            d=[0. if ('real_circle_obs_'+str(i)) in r['contact'] else r['surface'][i] for i in (0,1)]
            assert d==r['gap']
            for i,v in enumerate(d):
                low[i]=min(low[i],v)
                if v<.05 and first[i] is None:first[i]=k
            if k<=100:
                assert min(d)>=.05
                continue
            t=r['terms'];total=math.fsum(t);assert len(t)==10 and abs(total-r['reward'])<=1e-10
            other=math.fsum(t[:6]+t[7:]);ok=min(d)>=.05
            seq.append((total,t[6],ok,other))
            if not ok:seen=True
            if not seen or not ok:cleared.append(t[6])
    assert k==meta['steps']<=1800 and any(r['flags']) and clock<=1e-10
    assert r['status']==meta['status']
    names=r['contact'];p=set(names)
    if names:
        end='front' if p=={'real_circle_obs_0'} else 'rear' if p=={'real_circle_obs_1'} else 'both' if p=={'real_circle_obs_0','real_circle_obs_1'} else 'other'
        assert r['status']=='collision'
    else:
        assert k==1800 and not r['flags'][3]
        end='arrival' if r['flags'][1] else 'timeout'
    g=math.fsum(z[0] for z in seq);s=math.fsum(z[3] for z in seq)+math.fsum(cleared)
    assert abs(meta['rows'][0]['rtg']-g)<=1e-8
    return seq,prefix,dict(steps=k,end=end,contact=names,mm=[v*1000 for v in low],first=first,censored=[not v and k<1800 for v in first],
        full=not names and not any(first) and k==1800,G=g,S=s,own_recovered=g-s),clock

def difference(u,v,s,t):
    m=min(len(u),len(v))
    keep=[];cut=[];prior=False
    for a,b in zip(u,v):
        if not a[2] or not b[2]:
            prior=True;keep.append(b[1]-a[1])
        elif prior:cut.append(b[1]-a[1])
        else:keep.append(b[1]-a[1])
    def after(j):
        return math.fsum(b[j] for b in v[m:])-math.fsum(a[j] for a in u[m:])
    total=math.fsum(b[3] for b in v)-math.fsum(a[3] for a in u)+math.fsum(keep)
    common=math.fsum(b[0]-a[0] for a,b in zip(u,v))
    g=common+after(0);own=t['S']-s['S']
    assert abs(g-(t['G']-s['G']))<=1e-8
    def grade(z):return 0 if z['contact'] else 2 if z['full'] else 1
    i,j=grade(s),grade(t)
    tag=['both_contact','both_breach','both_pass'][i] if i==j else 'pass' if min(i,j)>0 else 'contact'
    return dict(common=common,tail=after(0),shared=m,extra_steps=len(v)-len(u),G=g,D=total,S=own,
        recovered=math.fsum(cut),extra=after(1),tag=tag,direction=sg(j-i),signs=[sg(z) for z in [g,total,own]])

def cycle_flags(xy,yz,xz):
    # A strict tournament on 3 items cycles iff every item wins once.
    wins=[0,0,0]
    for i,j,d in [(0,1,xy),(0,2,xz),(1,2,yz)]:
        if not sg(d):return [False,True]
        wins[j if d>0 else i]+=1
    return [wins==[1,1,1],False]

def triple(a,b,c):
    residue={k:math.fsum([a[k],-c[k],b[k]]) for k in ['G','S','D','recovered','extra']}
    flags={k:cycle_flags(a[k],b[k],c[k]) for k in 'GDS'}
    assert abs(residue['D']+residue['recovered']+residue['extra'])<=1e-8
    assert not flags['G'][0] and not flags['S'][0] and max(abs(residue[k]) for k in ['G','S'])<=1e-8
    h=abs(residue['D'])
    return dict(curl=residue,cycle_tie=flags,nonadd=h>1e-8,error_floor=h/3,
        equal=a['extra_steps']==b['extra_steps']==0,margin=min(abs(q['D']) for q in (a,b,c)) if flags['D'][0] else None)

def tests():
    assert cycle_flags(2.,1.,-3.)==[True,False] and cycle_flags(-1.,-1.,2.)==[True,False]
    assert cycle_flags(1.,1.,3.)==[False,False] and cycle_flags(3.,1e-10,-2.)==[False,True]
    a=[(1.,-1.,False,2.),(2.,-1.,True,3.)];b=[(2.,0.,True,2.),(1.,-.5,True,1.5),(0.,-2.,True,2.)]
    s=dict(G=3.,S=4.,full=False,contact=[]);t=dict(G=3.,S=3.,full=True,contact=[])
    d=difference(a,b,s,t);q=difference(b,a,t,s)
    assert d['D']==1.5 and d['recovered']==.5 and d['extra']==-2. and d['S']==-1.
    assert all(d[k]+q[k]==0 for k in ('G','D','S','recovered','extra','tail'))
    return 6

def aggregate(records):
    buckets=defaultdict(list);boxes=defaultdict(dict)
    for name,r in records.items():
        w=r['width'];kind=w+('_other' if r['arms']['N']['end']!='rear' else '_rear')
        labels=[kind,name[-1],w,name[6:11],name.split('_')[0][-2:],'all']
        for label in labels:
            boxes['five/'+label][name]=list(r['tri'].values())
            boxes['NLR/'+label][name]=[r['tri']['N>L>R']]
        for pair,v in r['edge'].items():
            p,q=pair.split('>')
            subsets=['five']
            if len(p)==len(q)==1:subsets.append('NLR')
            if q==p+'H':subsets.append('BH')
            for ss in subsets:
                for label in labels+[v['tag']]:buckets[ss+'/'+label].append(v)
    tri={};pairs={};gates={}
    for k,items in boxes.items():
        vals=[z for g in items.values() for z in g]
        a=Counter(cards=len(items),tri=len(vals))
        for kk,fn in [('nonadd',lambda z:z['nonadd']),('loop',lambda z:z['cycle_tie']['D'][0])]:
            a[kk]=sum(map(fn,vals));a['cards_'+kk]=sum(any(map(fn,row)) for row in items.values())
            a['equal_'+kk]=sum(fn(z) for z in vals if z['equal'])
        a['equal']=sum(z['equal'] for z in vals)
        for metric in ('extra','recovered'):a[metric]=sum(abs(z['curl'][metric])>1e-8 for z in vals)
        for metric in 'SDG':a[metric+'_tie']=sum(z['cycle_tie'][metric][1] for z in vals)
        tri[k]=dict(+a)
        if k.endswith('/all'):gates[k.split('/')[0]]=dict(additive=a['nonadd']==0,acyclic=a['loop']==0)
    for k,items in buckets.items():
        signal=[v for v in items if v['direction']];ctrl=[v for v in items if not v['direction']]
        a=Counter(n=len(items),control=len(ctrl),event=len(signal))
        for j,key in enumerate('GDS'):
            a[key+'_flip']=sum(z['signs'][j]!=z['signs'][0] for z in items)
            a[key+'_control_flip']=sum(z['signs'][j]!=z['signs'][0] for z in ctrl)
            a.update(key+str(z['direction']*z['signs'][j]) for z in signal)
        a['D_S_change']=sum(z['signs'][1]!=z['signs'][2] for z in items)
        pairs[k]=dict(+a)
        if k.endswith('/all'):
            gates[k.split('/')[0]+'_safe_and_preserved']={key:all(z['signs'][j]==(z['direction'] or z['signs'][0]) for z in items) for j,key in enumerate('GDS')}
    return dict(tri=tri,pairs=pairs,gates=gates)
def audit(g,stack):
    retired(get('START'));retired(get('RESULT'));assert not (O/'AUDIT_START.json').exists()
    x.write(O/'AUDIT_START.json',dict(reg=x.sha(O/'REGISTRATION.json'),result=x.sha(O/'RESULT.json'),cases=x.sha(O/'CASES.json'),**BASE,**x.identity()))
    nt=tests();cfg=x.read(H/'REGISTRATION.json');base=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    reg=get('REGISTRATION');ref=x.read(W/'COMPONENTS.json')['rows']
    data={};lines=shared=nh=0;err=clk=0.
    for i,k in enumerate(sorted(base)):
        for suffix in ('_M','_O'):
            n=k+suffix;c=cfg['cards'][n]
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
            assert c['split']=='TRAIN' and (c==base[k])==(suffix=='_O')
            arms={};values={};edge={};tri={};prefix={}
            for a,ix in [('N',0),('L',1),('R',2),('LH',1),('RH',2)]:
                check(g)
                home=H if len(a)==2 else T;ep=n+'-B'+str(ix)
                if suffix=='_O' and a in ('N','L'):
                    home=R/('t1111_early' if a=='N' else 't1109_fork');ep=k+'-B0'
                folder=home/'physical'/('slot'+str(i%16))/ep
                assert rel(folder/'ticks.jsonl.gz')==reg['paths'][n+':'+a]
                values[a],prefix[a],arms[a],e=decode(folder,cfg['actor_sha'])
                clk=max(clk,e);lines+=arms[a]['steps'];assert prefix[a][:100]==prefix['N'][:100]
                if len(a)==2:assert prefix[a]==prefix[a[0]] and all(z[2] for z in values[a][:500])
            for a,b in combinations(arms,2):
                v=edge[a+'>'+b]=difference(values[a],values[b],arms[a],arms[b]);shared+=v['shared']
                if b==a+'H':
                    h=ref[n+':'+a];nh+=1;assert v['tag']==h['tag'] and v['direction']==h['direction']
                    err=max([err]+[abs(h[j]-v[j]) for j in ['G','D','recovered','extra']])
            for a,b,d in combinations(arms,3):tri[a+'>'+b+'>'+d]=triple(edge[a+'>'+b],edge[b+'>'+d],edge[a+'>'+d])
            data[n]=dict(arms=arms,edge=edge,tri=tri,width=c['group'],speed=c['speed'])
    z=get('RESULT');assert z['reg']==x.sha(O/'REGISTRATION.json') and z['cases']==x.sha(O/'CASES.json')
    assert lines==z['lines']==449151 and shared==z['shared']<=1088000 and nh==z['old_pairs']==128 and err<=1e-8
    summary=aggregate(data);delta=compare(data,get('CASES'));compare(summary,z['summary']);check(g)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',tests=nt,lines=lines,shared=shared,arms=320,edges=640,
        triangles=640,old_pairs=nh,old_error=err,clock_error=clk,case_error=delta,summary=summary,start=x.sha(O/'AUDIT_START.json'),
        resources=g.stats(),**BASE,**x.identity()))
    print('audit',lines,shared,err,clk,delta,summary['gates'])
if __name__=='__main__':run(audit)

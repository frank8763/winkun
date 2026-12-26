"""Analytical audit of fixed risk margins; no model training or simulator."""
from t1178_control import *
from t1165_compare import match
from fractions import Fraction as F
from itertools import combinations,product
from collections import defaultdict,Counter
from math import isqrt
A=R/'t1238_risk_factors'
B=R/'t1237_risk_direction'
P=D/'T1239_SCALE_COMPATIBILITY.md'
PRIOR='518bf5220171f1262d2bd47b8a23fdc4fb192e6963f43a3ef124915a8f3acbc1'
Q=F(1.9238976427636034); TIE=F(1,10**10)
Z=F(0);U=F(1)
def freeze():
    ack=A/'RECEIPT.sha256'
    assert sha(P)=='35fd9f9cde61d7d900e8abbf18fc3be466b6d5b18306a72174d54d33a03127d4'
    assert sha(ack)=='a122c475132d23103d2c1296a5e93c489c811efbb2f3f2b3789714177e9bae43'
    pins={rel(ack):sha(ack)}
    for file in (ack,A/'SHA256.txt'):
        verify(pins)
        for s in file.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    ids=set(map(tuple,load(A/'REGISTRATION.json')['retired']))
    for f in [A/'REGISTRATION.json',A/'LOCAL_READBACK.json',A/'CLOSEOUT.json',*A.glob('*_IDENTITY.json')]:
        x=load(f);ids.add((x['pid'],x['ticks']))
    assert load(A/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert sha(A/'RESULT.json')=='0f54a79f3bfa282fcd590d0705ab069aba88efb0b58f773c31244dab989785bc'
    verify(load(B/'SEAL.json')['files'])
    src=load(A/'REGISTRATION.json')['source'];assert len(src['pairs'])==448 and len(src['tasks'])==672
    return pins,ids,dict(pairs=src['pairs'],forecast=rel(B/'MAIN_FORECAST.json'),training_authorized=False,prior_seen=True)
def compare(a,b):
    s=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,s);return s
def val(poly,x):
    a,b,c=poly
    return (a*x+b)*x+c
def line(f,x):return f[0]+f[1]*x
def cold_poly(left,right,dp):
    cuts={Z,U}
    for arm in [left,right]:
        for (c,b),(d,e) in combinations(arm,2):
            if b!=e:
                x=(d-c)/(b-e)
                if Z<x<U:cuts.add(x)
    knots=sorted(cuts);rows=[]
    for lo,hi in zip(knots,knots[1:]):
        poly=[Z,Z,dp];roles=[]
        for arm,sign in ((left,1),(right,-1)):
            i=max(range(3),key=lambda i:line(arm[i],(lo+hi)/2))
            c,b=arm[i];roles.append(i)
            for j,coef in enumerate((b*b,2*c*b,c*c)):poly[j]+=sign*coef/250
        if rows and rows[-1][2]==roles:
            assert rows[-1][3]==poly
            rows[-1][1]=hi
        else:rows.append([lo,hi,roles,poly])
    return rows
def active(ls):
    pieces=[]
    for i,(c,b) in enumerate(ls):
        lo,hi=Z,U
        for j,(k,m) in enumerate(ls):
            if j==i:continue
            if m==b:
                if k>c or (k==c and j<i):hi=Z
            elif m>b:hi=min(hi,(c-k)/(m-b))
            else:lo=max(lo,(k-c)/(b-m))
        if lo<hi:pieces.append((i,lo,hi))
    return pieces
def main_poly(a,b,dp):
    def price(ls,t):return max(d+t*s for d,s in ls)**2/250
    states=[]
    for (i,l,u),(j,v,w) in product(active(a),active(b)):
        x,y=max(l,v),min(u,w)
        if y<=x:continue
        m=(x+y)/2
        p,q,r=[price(a,t)-price(b,t)+dp for t in [x,m,y]]
        qa=((r-q)/(y-m)-(q-p)/(m-x))/(y-x)
        qb=(r-p)/(y-x)-qa*(x+y)
        states.append([x,y,[i,j],[qa,qb,p-x*(qb+x*qa)]])
    return sorted(states)
def pack(src,ind):
    frozen=load(ROOT/src['forecast'])['forecasts']
    groups=defaultdict(list);stars=defaultdict(list)
    assert len(frozen)==672 and len({tuple(z[0]) for z in frozen.values()})==672
    for key,(ids,action,z) in frozen.items():
        groups[ids[0]].append(key)
    for name,(a,b) in src['pairs'].items():
        h=frozen[a][0][0];assert h==frozen[b][0][0];stars[h].append((a,b))
    assert len(groups)==len(stars)==224
    arms={};limits={};probes=[];tops={}
    for h,keys in groups.items():
        a,r=zip(*stars[h])
        assert len(set(a))==1 and len(r)==len(set(r)) and set(keys)==set(a+r) and a[0] not in r
        data=[frozen[k][2] for k in keys]
        if data[0] is None:
            assert all(z is None for z in data);continue
        if ind:
            top=[max(F(z[1][j]) for z in data) for j in range(2)]
        else:
            top=list(map(F,map(max,zip(*(z[1] for z in data)))))
        tops[h]=list(map(float,top))
        for key,(mu,sd,p,_) in zip(keys,data):
            if ind:
                ls=[(Z,Z)]+[(50-F(u)+Q*F(v),Q*(m-F(v))) for u,v,m in zip(mu,sd,top)]
                ends=[max(line(d,t) for d in ls)**2/250 for t in (Z,U)]
            else:
                v0=[50-(F(m)-Q*F(s)) for m,s in zip(mu,sd)]
                v1=[50+Q*s-F(m) for m,s in zip(mu,top)]
                ls=[(Z,Z)]+[(u,v-u) for u,v in zip(v0,v1)]
                ends=[max([Z]+v)**2/250 for v in (v0,v1)]
            assert ends[1]>=ends[0]
            arms[key]=(ls,F(p));limits[key]=list(map(str,ends))
    table={}
    for name,(a,b) in src['pairs'].items():
        if a not in arms:
            assert b not in arms;table[name]=None;continue
        l,p=arms[a];r,q=arms[b];dp=5*(p-q)
        pieces=(cold_poly if ind else main_poly)(l,r,dp)
        assert 1<=len(pieces)<=7 and pieces[0][0]==0 and pieces[-1][1]==1
        for prev,nxt in zip(pieces,pieces[1:]):
            assert prev[1]==nxt[0] and val(prev[-1],prev[1])==val(nxt[-1],nxt[0])
        table[name]=dict(h=frozen[a][0][0],pc=str(dp),
            pieces=[[str(x),str(y),roles,list(map(str,v))] for x,y,roles,v in pieces])
        if not ind:
            for x,y,_,v in pieces:
                for t in (x,(x+y)/2,y):
                    probes.append(([frozen[o][2] for o in (a,b)], tops[frozen[a][0][0]],
                      float(t),float(val(v,t))))
    assert len(arms)==610 and sum(z is not None for z in table.values())==406
    return dict(curves=table,limits=limits),probes
def cuda_check(probes):
    import torch as t
    t.set_num_threads(1)
    def gpu(z):return t.as_tensor(z,device='cuda',dtype=t.float64)
    m=gpu([[r[0] for r in p[0]] for p in probes]);s=gpu([[r[1] for r in p[0]] for p in probes])
    pc=gpu([[r[2] for r in p[0]] for p in probes]);top=gpu([v[1] for v in probes])[:,None,:]
    f=gpu([v[2] for v in probes])[:,None,None]
    lower=m-float(Q)*((1-f)*s+f*top)
    pen=10*t.relu((50-lower.min(2).values)/50)**2+5*pc
    err=(pen[:,0]-pen[:,1]-gpu([v[3] for v in probes])).abs().max().item()
    assert err<=1e-9
    return dict(probes=len(probes),max_error=err)

def exact_roots(f,l,u):
    """Root enclosures via exact square comparison on the binary rationals."""
    a,b,c=f
    if a==0:
        if b==0:return [(l,l),(u,u)] if c==0 else []
        r=-c/b
        return [(r,r)] if l<=r<=u else []
    center=-b/(2*a);d=center**2-c/a
    if d<0:return []
    n,m=d.numerator,d.denominator
    p,q=isqrt(n),isqrt(m)
    if p*p==n and q*q==m:small=large=F(p,q)
    else:
        den=2**144
        k=isqrt((n*den**2)//m);small,large=F(k,den),F(k+1,den)
        assert small**2<d<large**2
    ans=[]
    for x,y in sorted({(center-large,center-small),(center+small,center+large)}):
        if y<l or x>u:continue
        assert l<=x<=y<=u and val(f,x)*val(f,y)<=0
        ans.append((x,y))
    return ans
def bracket_roots(f,l,u):
    """Independent isolation by strict monotonicity and exact bisection."""
    a,b,c=f;ends=[l,u]
    if a and l< -b/(2*a)<u:ends.insert(1,-b/(2*a))
    roots=[(x,x) for x in ends if not val(f,x)]
    for x,y in zip(ends,ends[1:]):
        left=val(f,x)
        if left*val(f,y)>=0:continue
        for _ in range(128):
            mid=(x+y)/2;w=val(f,mid)
            if not w:x=y=mid;break
            if left*w>0:x=mid
            else:y=mid
        assert val(f,x)*val(f,y)<=0
        roots.append((x,y))
    return sorted(roots)
def extrema(f,x,y,ind):
    if ind:
        v=[val(f,x),val(f,y)]
        if f[0]!=0:
            t=-f[1]/(2*f[0])
            if x<t<y:v.append(val(f,t))
        return min(v),max(v)
    a,b,c=f;lo,hi=sorted((val(f,x),val(f,y)))
    if (2*a*x+b)*(2*a*y+b)<0:
        v=c-b*b/(4*a)
        if a>0:lo=v
        else:hi=v
    return lo,hi
def synth(ind):
    fn=exact_roots if ind else bracket_roots
    for abc,roots in [((0,0,0),[Z,U]),((0,0,1),[]),((0,2,-1),[F(1,2)]),
        ((4,-4,1),[F(1,2)]),((1,-1,0),[Z,U]),((1,-3,1),None),((1,0,-1),[U])]:
        f=tuple(map(F,abc));rs=fn(f,Z,U)
        if roots is None:assert len(rs)==1 and rs[0][1]-rs[0][0]<=F(1,10**24)
        else:assert [x for x,y in rs]==roots and all(x==y for x,y in rs)
    l=[(Z,Z),(U,-U),(Z,U)];r=[(Z,Z),(Z,Z),(-U,Z)]
    v=(cold_poly if ind else main_poly)(l,r,Z)
    assert len(v)==2 and v[0][1]==F(1,2) and v[1][2]==[2,0]
    assert extrema((-U,U,F(-1,4)),Z,U,ind)[1]==0
def compact(roots):
    # Endpoints belonging to adjacent pieces are equal rationals, not toleranced.
    out=sorted(set(roots))
    for x,y in out:assert Z<=x<=y<=U and y-x<=F(1,10**24)
    assert all(a[1]<b[0] for a,b in zip(out,out[1:])), 'unresolved root separation'
    return out
def eval_curve(curve,t):
    for l,u,f in curve:
        if l<=t<=u:return val(f,t)
    raise AssertionError('missing segment')
def bounds(pts):return [[str(x),str(y)] for x,y in pts]
def locations(pts):return [float((x+y)/2) for x,y in pts]
def side_boxes(keys,boxes,ind):
    """Simultaneous feasibility. Each same-history star has one shared original action."""
    if not keys:return True
    if ind:
        # Each constraint requires P_v > P_u + delta. Strict bit is propagated with the value.
        low={};high={};edges=[]
        for name in keys:
            a,b,base,s,la,ha,lb,hb=boxes[name]
            low[a]=(la,False);low[b]=(lb,False);high[a]=ha;high[b]=hb
            edges.append((b,a,TIE-base) if s>0 else (a,b,TIE+base))
        for _ in range(len(low)+1):
            changed=False
            for u,v,w in edges:
                cand=(low[u][0]+w,True)
                if cand>low[v]:
                    low[v]=cand;changed=True
                    if cand>(high[v],False):return False
            if not changed:return True
        raise AssertionError('non-star')
    lows=[];highs=[]
    for name in keys:
        a,b,base,s,la,ha,lb,hb=boxes[name]
        if s>0:lows.append(lb+TIE-base)
        else:highs.append(hb-TIE-base)
    if lows and max(lows)>=ha:return False
    if highs and min(highs)<=la:return False
    return not lows or not highs or max(lows)<min(highs)
def tally(src,data,ind):
    # The archive is already scored. No labels or base terms are used by either polynomial builder.
    prior=load(A/('INDEPENDENT.json' if ind else 'MAIN.json'))['data']['pairs']
    common_base=load(A/'MAIN.json')['data']['pairs']
    assert set(prior)==set(src['pairs'])
    report={};certs={};bykind=defaultdict(set);boxes={};curves={};cuts=[(Z,Z),(U,U)]
    err=0.;always=never=both=0
    for name,z in data['curves'].items():
        row=prior[name];s=row['safer']
        if z is None:
            assert row['old'] is None
            report[name]=None;continue
        assert abs(row['base']-common_base[name]['base'])<=1e-9
        base=F(common_base[name]['base']);k=row['kind']
        lkey,rkey=src['pairs'][name]
        la,ha=map(F,data['limits'][lkey]);lb,hb=map(F,data['limits'][rkey])
        cc=base+F(z['pc']);curve=[];ext=[]
        for x,y,roles,co in z['pieces']:
            x,y=F(x),F(y);a,b,c=map(F,co);f=(a,b,c+base)
            curve.append((x,y,f))
            ext.extend(extrema(f,x,y,ind))
        first,last=eval_curve(curve,Z),eval_curve(curve,U)
        assert first==cc+la-lb and last==cc+ha-hb
        err=max(err,abs(float(first)-row['old']),abs(float(last)-row['common']))
        mn,mx=min(ext),max(ext)
        always+=int(mn>TIE);never+=int(mx< -TIE);both+=int(mn< -TIE and mx>TIE)
        result=report[name]=dict(kind=k,h=z['h'],minimum=float(mn),maximum=float(mx),original=float(first),common=float(last))
        if s==0:continue
        assert k in ('gain','loss','collision')
        bykind[k].add(name)
        if k=='collision' and row['full']:bykind['full_collision'].add(name)
        boxes[name]=(lkey,rkey,cc,s,la,ha,lb,hb)
        if ind:best=s*(cc+(ha-lb if s==1 else la-hb))
        else:best=s*cc+max(s*la,s*ha)+max(-s*lb,-s*hb)
        margins=[];local=[]
        for x,y,(a,b,c) in curve:
            f=(s*a,s*b,s*c-TIE)
            local.extend((exact_roots if ind else bracket_roots)(f,x,y))
            margins.append((x,y,f))
        curves[name]=margins
        local=compact([(Z,Z),(U,U)]+local);certs[name]=bounds(local);cuts.extend(local)
        vals=[eval_curve(margins,(p[1]+q[0])/2)>0 for p,q in zip(local,local[1:])]
        top=max(s*mn,s*mx);bottom=min(s*mn,s*mx)
        assert top<=best and any(vals)==(top>TIE)
        result.update(sign=s,full=row['full'],wins_at_zero=s*first>TIE,wins_at_one=s*last>TIE,
            cuts=locations(local),win_open=vals,best_signed=float(top),worst_signed=float(bottom),
            always=bottom>TIE,possible=top>TIE,box_best=float(best),box_possible=best>TIE,
            normalized_gap=float(max(Z,TIE-best)))
    assert err<=1e-9
    assert [len(bykind[k]) for k in ['gain','loss','collision','full_collision']]==[9,4,45,16]
    pts=compact(cuts);events=[]
    for p,q in zip(pts,pts[1:]):
        t=(p[1]+q[0])/2
        events.append({n for n,margins in curves.items() if eval_curve(margins,t)>0})
    # A strict win at a knot also holds in a relative neighborhood. An isolated point cannot improve any conjunction.
    gain,loss,hit=[bykind[k] for k in ('gain','loss','collision')]
    good={k for k in curves if report[k]['wins_at_zero']}
    goodg=good&gain;goodh=good&hit
    recover={k for k in loss if report[k]['wins_at_one']}
    assert [len(goodg),len(goodh),len(recover)]==[6,26,3]
    groups={}
    families=dict(bykind,retained=good,protected_gain=goodg,protected_hit=goodh,loss_three=recover,
        six_and_three=goodg|recover,six_and_four=goodg|loss,retained_and_three=good|recover,
        retained_and_four=good|loss,all_safety=gain|loss,all_known=set(curves))
    for label,keys in families.items():
        per=defaultdict(list)
        for n in keys:per[report[n]['h']].append(n)
        bad_box=sorted(k for k in keys if not report[k]['box_possible'])
        bad=sorted(k for k in keys if not report[k]['possible'])
        star_fail=[h for h,ns in per.items() if not side_boxes(ns,boxes,ind)]
        result=dict(n=len(keys),original=len(keys&good),always=sum(report[n]['always'] for n in keys),
             impossible=bad,box_impossible=bad_box,box_bad_histories=sorted(star_fail),
             box_feasible=not star_fail,max_strict=max(len(w&keys) for w in events),
             intervals=[[float((pts[i][0]+pts[i][1])/2),float((pts[i+1][0]+pts[i+1][1])/2)] for i,w in enumerate(events) if keys<=w])
        assert bool(result['intervals'])==(result['max_strict']==len(keys))
        groups[label]=result
    limits={}
    for desc,protect in [('keep_gain6',goodg),('keep_hit26',goodh),('keep_both',good),('repair_three',recover),('keep_gain_and_repair_three',goodg|recover)]:
        allowed=[w for w in events if protect<=w]
        limits[desc]=None if not allowed else dict(max_loss_fixed=max(len(w&loss) for w in allowed),
            max_gain_kept=max(len(w&goodg) for w in allowed),max_contact_kept=max(len(w&goodh) for w in allowed),
            max_contact_correct=max(len(w&hit) for w in allowed),max_net_safe=max(len(w&(gain|loss)) for w in allowed))
    summary=dict(groups=groups,limits=limits,endpoint_error=err,critical_count=len(pts)-2,
        strictly_positive=always,strictly_negative=never,both_signs=both,eligible=len(curves),unestimated=448-len([n for n in report if report[n] is not None]))
    return dict(summary=summary,pairs=report),certs

def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role in ('COLD_POLY','MAIN_POLY'):
            ind=role=='COLD_POLY'
            assert not (out/'INDEPENDENT_START.json').exists()
            synth(ind)
            data,tests=pack(src,ind)
            finish(out,role,'EXACT_PIECES',data=data,fixtures=True,labels_read=False,
                   gpu_crosscheck=None if ind else cuda_check(tests))
        elif role=='SEAL':
            files=[out/(n+'_POLY.json') for n in ('COLD','MAIN')]
            a,b=[load(p) for p in files]
            assert a['data']==b['data'] and not a['labels_read'] and not b['labels_read']
            finish(out,role,'EXACT_RATIONAL_MATCH',files={rel(f):sha(f) for f in files},
                pieces=sum(len(z['pieces']) for z in a['data']['curves'].values() if z),gpu_validation=b['gpu_crosscheck'])
        elif role in ('INDEPENDENT','MAIN'):
            verify(load(out/'SEAL.json')['files'])
            ind=role=='INDEPENDENT'
            data=load(out/('COLD_POLY.json' if ind else 'MAIN_POLY.json'))['data']
            answer,bounds=tally(src,data,ind)
            finish(out,role,'OFFLINE_MATH_ONLY',analysis=answer,enclosures=bounds,prior_seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(name+'.json')) for name in ('INDEPENDENT','MAIN')]
            stats=compare(a['analysis'],b['analysis'])
            width=Z
            for name,z in a['enclosures'].items():
                w=b['enclosures'][name];assert len(z)==len(w)
                for x,y in zip(z,w):
                    l,r=map(F,x);u,v=map(F,y)
                    assert max(l,u)<=min(r,v)
                    width=max(width,r-l,v-u)
            assert width<=F(1,10**24)
            summ=a['analysis']['summary']
            assert summ['unestimated']==42 and summ['eligible']==58
            finish(out,role,'DIAGNOSTIC_ONLY_NO_TRAINING',summary=summ,comparison=stats,root_width=float(width),
                independent=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),geometry=sha(out/'SEAL.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1239','t1239_scale_compatibility',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
        ['COLD_POLY','MAIN_POLY','SEAL','INDEPENDENT','MAIN','RESULT']],dict(MiB=64,inputs=672,pairs=448,pieces_per_pair=7))

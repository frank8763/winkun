"""Cold route. Direct signed tick sums, scalar channel weights, archived posterior odds."""
import math,gzip,hashlib
from t1168_io import *
from t1098_independent import gap

def effects(m,f,a):
    d,s=a
    u=(1+d)**2/4
    b=[u,s,s*s,u*s,u*s*s,d,d*d*s*s]
    v=dict(feature=f)
    t=next((k/100 for k in range(20,81) if min(gap(v,k/100,i) for i in (4,10))<0),.8)
    def clamp(x):return max(-.5,min(.5,x))
    c=[1,3*(t-.8),7*(t-.8)**2,f[8]/4,clamp(4*(f[13]-.235)),clamp(4*f[17]),clamp(60*(f[18]-.064))]
    kernel=[math.exp(-.5*(((d-x)/.155)**2+((s-y)/.23)**2)) for x in (.12,.34,.55,.72)
            for y in (-.9,-.55,-.25,0,.25,.55,.9)]
    features=[j*e for j in c for e in b+[s**3,s**4,d*s,d*d,d*s**3]+kernel]
    q=[math.fsum((x-y)*w[j] for x,y,w in zip(features,m['center'],m['beta'],strict=True)) for j in (1,2,3)]
    z=[1,f[8],f[4],f[10],f[7],f[13],f[17],f[18],*b,*[x*f[8] for x in b]]
    raw=[gap(v,.8,i) for i in (4,10)]
    mm=[g+math.fsum(x*y for x,y in zip(w,z,strict=True)) for g,w in zip(raw,m['corr'])]
    def fee(h):return 12/(1+math.exp(max(-60,min(60,5*min(h)))))
    return list(map(float,q+[fee(raw)-fee(mm)]))

def run():
    out=start('INDEPENDENT')
    f=load(R/'t1168_real_support/INDEPENDENT.json')['findings']
    pred=load(R/'t1169_frozen_transfer/INDEPENDENT.json')['findings']
    model=load(R/'t1099_value_r2/model4.json')
    source={k:v for p in (C/'cold').glob('slot*/RESULT.json') for k,v in load(p)['cases'].items()}
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    pairs={}; windows={}; totals={}; consumed=0; prefixes={}
    def arm(n):
        nonlocal consumed
        assert n not in totals
        z=source[n]
        with gzip.open(paths[n],'rb') as fp:
            raw=list(fp)
        h=hashlib.sha256(b''.join(raw[:500])).hexdigest()
        assert prefixes.setdefault(z['name'],h)==h
        ticks=[json.loads(s) for s in raw]
        consumed+=len(ticks)
        for j,w in enumerate(ticks,1):
            assert w['step']==j and abs(w['time']-j/500)<1e-10 and (j==len(ticks))==(w['status']!='running')
            assert abs(math.fsum(w['terms'])-w['reward'])<1e-10 and bool(w['contact'])==w['flags'][0]
        key=n+':5'; r=f['rows'][key]; p=pred['pred'][key]
        assert len(ticks)==z['end_step']==r[7] and ticks[-1]['contact']==z['contact'] and ticks[-1]['status']==z['terminal']==r[6]
        u=ticks[500:]
        a=[math.fsum(w['terms'][j] for w in u) for j in range(10)]
        assert max(abs(x-y) for x,y in zip(a,z['terms']))<1e-9 and abs(math.fsum(a)-r[5])<1e-9
        e=effects(model,p[0],r[1])
        assert abs(p[8][0]-p[8][1]-math.fsum(e))<=1e-9
        totals[n]=[r[1],r[6],z['contact'],r[7],r[7]-500,r[5],a,e]
        if n+':6' in f['rows']:
            key=n+':6'; r=f['rows'][key]; p=pred['pred'][key]
            last=ticks[-1]
            event=('rear' if 'real_circle_obs_1' in last['contact'] else 'front') if last['contact'] else ('none' if len(ticks)==900 else 'censored')
            assert event==r[3] and len(ticks)-600==r[2]
            v=[r[2],event,p[5],p[3],p[1][1],r[4][1]]
            if event=='rear' and r[2]==300:
                assert last['flags']==[True,False,False,False] and last['contact']==['real_circle_obs_1']
                g=[float(gap(dict(feature=p[0]),.6,i)) for i in (4,10)]
                q,x,y=p[3]
                lf,lr=math.log(x/q),math.log(y/q)
                v+=[g,p[1],p[2],[m-2.161338027648744*s for m,s in zip(p[1],p[2])],
                    [lf,lr],[lf+g[0]/10,lr+g[1]/10],math.log((x+y)/q),.5-x-y,
                    [1000*c for c in ticks[-2]['gap']],[1000*c for c in last['gap']],
                    [1000*c for c in last['surface'][:2]],last['contact'],last['status']]
            windows[n]=v
        return u
    for key,order in pred['pairs'].items():
        start_id,tile,ij=key.split(':')
        if ij not in ('01','23'):continue
        if len(pairs)%18==0:health()
        i,j=divmod(int(tile),11)
        ns=[start_id+'-B'+str(1000+22*(2*i+int(k)//2)+2*j+int(k)%2) for k in ij]
        lo,hi=map(arm,ns)
        l,h=[f['rows'][n+':5'] for n in ns]
        assert l[0]==h[0] and l[1][0]==h[1][0] and l[1][1]<h[1][1]
        a=min(len(lo),len(hi)); b=min(100,a)
        def delta(x,y):
            return [math.fsum([w['terms'][j] for w in hi[x:y]]+[-w['terms'][j] for w in lo[x:y]]) for j in range(10)]
        pieces=[delta(0,b),delta(b,a),delta(a,None)]
        pred4=[y-x for x,y in zip(totals[ns[0]][-1],totals[ns[1]][-1])]
        pairs[key]=[ns,order,pieces,pred4]
    assert len(paths)==len(totals)==572 and len(prefixes)==72 and consumed==482808
    finish(out,'INDEPENDENT','TICK_ODDS_COLD',read_main=False,findings=dict(arms=totals,windows=windows,pairs=pairs,decoded=consumed))
if __name__=='__main__':run()

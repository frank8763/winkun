"""T1263: pathwise return median and paired stopping times. Frozen predictions only."""
from t1262_expect import D0,I,P,B,extract,forward,mmap,cold_terms,main_terms,cross,resource
from t1178_control import *
import numpy as np, math
PRE=R/'t1262_survival_clock'
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def scalar(a,b,w):
    l,h=0.,1.;cells=[];L=len(a);Q=[];near=[];running=0.;p=0.
    for j,(x,y,z) in enumerate(zip(a.tolist(),b.tolist(),w.tolist()),1):
        running+=math.fsum(z);p+=z[6]
        Q.append(running-z[9]-12.);near.append(p)
        if l>=h:continue
        u,v=l,h
        for d,i in zip(x,y):
            if d<=0 and i<=0:u=v;break
            if d<=0:u=max(u,-d/(i-d))
            if i<=0:v=min(v,d/(d-i))
        if u>=v:cells.append((l,h,j));l=h
        else:
            if l<u:cells.append((l,u,j))
            if v<h:cells.append((v,h,j))
            l,h=u,v
    if l<h:cells.append((l,h,L+1))
    cells.sort();Q.append(running);near.append(p)
    atoms=sorted((Q[j-1],r-l) for l,r,j in cells)
    def half(seq):
        acc=0.
        for value,m in seq:
            acc+=m
            if acc>=.5-1.e-14:return value
        raise ValueError('mass')
    med=(half(atoms)+half(reversed(atoms)))/2
    stops=[next((j for j,x in enumerate(g,1) if min(x)<=0),L+1) for g in [a.tolist(),b.tolist()]]
    return dict(c=cells,q=Q,p=near,L=L,end=stops),float(med)
def vector(a,b,w,device):
    import torch as t
    x,y,z=[t.tensor(o,dtype=t.float64,device=device) for o in (a,b,w)]
    L=len(a);delta=y-x
    root=x/t.where(delta!=0,-delta,1.)
    lo=t.where(delta>0,root,t.where((delta==0)&(x<=0),1.,0.)).amax(1).clamp(0,1).cummax(0).values
    hi=t.where(delta<0,root,1.).amin(1).clamp(0,1).cummin(0).values
    # Only positive intervals represent survival. Both sides of a collapse have the same stop.
    lo=t.cat((x.new_zeros(1),lo));hi=t.cat((x.new_ones(1),hi))
    mass=(hi-lo).relu();weights=t.cat((mass[:-1]-mass[1:],mass[-1:]))
    cumulative=z.sum(1).cumsum(0)
    Q=t.cat((cumulative-12.-z[:,9],cumulative[-1:]))
    near=z[:,6].cumsum(0);near=t.cat((near,near[-1:]))
    ordered,idx=Q.sort();weights=weights[idx]
    def half(q,m):return q[(m.cumsum(0)>=.5-1.e-14).to(t.int64).argmax()]
    med=(half(ordered,weights)+half(ordered.flip(0),weights.flip(0)))*.5
    steps=t.arange(1,L+1,device=device)
    stops=t.where(t.stack((x,y)).amin(2)<=0,steps,L+1).amin(1).tolist()
    active=hi[:-1]>lo[:-1];dead=hi[1:]<=lo[1:]
    ll=t.where(dead,hi[:-1],lo[1:]);hh=t.where(dead,hi[:-1],hi[1:])
    left=t.stack((lo[:-1],ll,steps),1)[active&(ll>lo[:-1])]
    right=t.stack((hh,hi[:-1],steps),1)[active&(hh<hi[:-1])].flip(0)
    last=t.stack((lo[-1:],hi[-1:],x.new_full((1,),L+1)),1)[mass[-1:]>0]
    cells=[(u,v,int(j)) for u,v,j in t.cat((left,last,right)).tolist()]
    return dict(c=cells,q=Q.tolist(),p=near.tolist(),L=L,end=stops,lo=lo,hi=hi),float(med)
def describe(t,m):
    c=t['c'];L=t['L'];q=t['q']
    assert len(c)<=2*L+1 and c[0][0]==0 and c[-1][1]==1 and all(r==u for (_,r,_),(u,_,_) in zip(c,c[1:]))
    assert all(l<r and 1<=j<=L+1 for l,r,j in c)
    return dict(M=m,mean=math.fsum((r-l)*q[j-1] for l,r,j in c),duration=math.fsum((r-l)*min(j,L) for l,r,j in c),
                hit=math.fsum(r-l for l,r,j in c if j<=L),end=t['end'],bound=[q[j-1] for j in t['end']],cells=len(c))
def joint(a,b,cold):
    L=a['L'];assert L==b['L']
    if cold:
        i=j=0;vals=[];common=[];tail=[];duration=[0.]*3;clock=[0.]*3;order=[0.]*3
        while i<len(a['c']) and j<len(b['c']):
            x,u,r=a['c'][i];y,v,s=b['c'][j];m=min(u,v)-max(x,y)
            assert m>0
            l,h=min(r,L),min(s,L);p=min(l,h)-1
            d=b['q'][s-1]-a['q'][r-1];vals.append(d)
            near=b['p'][p]-a['p'][p]
            common.append(m*near);tail.append(m*((b['p'][h-1]-b['p'][p])-(a['p'][l-1]-a['p'][p])))
            for hist,delta in ((duration,h-l),(clock,s-r),(order,d)):hist[1+sign(delta)]+=m
            i+=int(u<=v);j+=int(v<=u)
        w=[math.fsum(common),math.fsum(tail)];bounds=[min(vals),max(vals)]
    else:
        import torch as t
        dev=a['lo'].device
        def tensor(x):return t.as_tensor(x,dtype=t.float64,device=dev)
        def overlap(x,y):return (t.minimum(x['hi'][:-1],y['hi'][1:])-t.maximum(x['lo'][:-1],y['lo'][1:])).relu()
        com=(t.minimum(a['hi'],b['hi'])-t.maximum(a['lo'],b['lo'])).relu()
        plus=overlap(a,b)-com[1:];minus=overlap(b,a)-com[1:]
        def distribution(n):
            x=float(minus[:n].sum());y=float(plus[:n].sum());return [x,1.-x-y,y]
        clock=distribution(L);duration=distribution(L-1)
        def flow(o):
            inc=t.diff(tensor(o['p'][:L]),prepend=com.new_zeros(1))
            return t.stack([inc@com[:-1],inc@((o['hi'][:-1]-o['lo'][:-1]).relu()-com[:-1])])
        w=(flow(b)-flow(a)).tolist()
        ca,cb=[tensor(o['c']) for o in (a,b)]
        ends=t.cat((ca[:,1],cb[:,1])).unique(sorted=True)
        weights=t.diff(ends,prepend=ends.new_zeros(1))
        def val(o,c):return tensor(o['q'])[c[t.searchsorted(c[:,1].contiguous(),ends),2].long()-1]
        diff=val(b,cb)-val(a,ca);bounds=[float(diff.min()),float(diff.max())]
        order=[float(weights[mask].sum()) for mask in (diff< -1e-10,diff.abs()<=1e-10,diff>1e-10)]
    for h in [duration,clock,order]:assert abs(sum(h)-1)<1e-9 and min(h)>=-1e-9
    return dict(duration=duration,clock=clock,order=order,near=w,range=bounds)
def fixtures():
    resp=[]
    for a,b in [([[1,1],[0,1]],[[1,1],[0,1]]),([[-1,1],[1,3]],[[3,1],[1,-1]]),([[1,-1],[1,1]],[[1,1],[-3,1]])]:
        x,y=map(lambda z:np.asarray(z,dtype=float),(a,b))
        w=np.zeros((2,10));w[:,6]=[-1.,-2.];w[:,9]=-.02
        paths=[]
        for cold in (True,False):
            fn=scalar if cold else lambda p,q,z:vector(p,q,z,'cpu')
            t,m=fn(x,y,w);r,n=fn(y,x,w)
            paths.append(dict(a=describe(t,m),b=describe(r,n),pair=joint(t,r,cold)))
        from t1240_response import compare
        compare(*paths);resp.append(paths[0])
    assert resp[0]['a']['end']==[2,2] and resp[0]['pair']['duration']==[0.,1.,0.]
    assert resp[1]['a']['hit']==.5 and abs(resp[1]['a']['M']-(-13.-3.04)/2)<1e-9
    assert resp[2]['a']['hit']==1. and resp[2]['pair']['near']==[0.,0.]
    return resp

def worker(jobs,cold,out):
    gd,gi=[mmap(t/'FORECAST_TRACE.npy') for t in (D0,I)]
    res={}
    for j,(n,k,f,dr,ir,cmd,people) in enumerate(jobs):
        if j%10==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as fd:h,act,ids=extract(fd,k,cold)
        assert ids==dr['ids']==ir['ids'] and act.astype('f4').tolist()==cmd[0] and len(cmd)==18-k
        pos=dr['start'];L=dr['length']
        assert pos==ir['start'] and L==ir['length']==100*(18-k)
        z=gd[pos:pos+L];q=np.vstack((z[:,:13],dr['last']))
        raw=(q,forward(people,L,cold),10*h[-1,51:53],h[-1,117:119],cmd)
        x=z[:,13:15].copy();y=gi[pos:pos+L,13:15].copy()
        res[n]=scalar(x,y,cold_terms(*raw,False)) if cold else (x,y,raw)
    return res
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    d,i,p,b,e=[load(v/'FORECAST.json') for v in (D0,I,P,B,PRE)]
    for v in (d,i,p,b,e):
        assert not v['labels_read'];verify(v['arrays'])
    jobs=[];arms={};paths={}
    for n,(k,f) in sorted(src['tasks'].items()):
        dr,ir,pr=[v['records'][n] for v in (d,i,p)]
        old=e['arms'][n];z=b['predictions'][n]
        assert dr['ids']==ir['ids']==pr['ids']==z['ids']==old['ids'] and dr['valid']==ir['valid']==old['valid']
        arms[n]=dict(valid=old['valid'],k=k)
        if dr['valid']:jobs.append((n,k,f,dr,ir,pr['actions'],z['people']))
    rows={n:v for part in parallel(out,role,cold,jobs) for n,v in part.items()}
    assert len(rows)==len(jobs)==610
    total=0
    for j,(n,k,f,dr,ir,*_) in enumerate(jobs):
        if j%24==0:resource(out)
        raw=rows.pop(n)
        if cold:path,m=raw
        else:
            x,y,z=raw;path,m=vector(x,y,main_terms(*z,False),'cuda')
        t=describe(path,m);paths[n]=path;total+=path['L'];old=e['arms'][n]
        assert max(abs(t[k]-old[z]) for k,z in [('mean','G'),('hit','hit'),('duration','duration')])<=1e-9
        assert abs(t['bound'][0]-dr['case']['G'])<=1e-9
        for u,r in zip(t['end'],(dr,ir)):
            assert u==(r['case']['stop'] if r['case']['event']!='none' else path['L']+1)
        arms[n].update(t)
    groups={}
    for field in ('orders','registered','squares'):
        g=groups[field]={}
        for j,(k,r) in enumerate(e['groups'][field].items()):
            if j%64==0:resource(out)
            ns=r['names'];v=g[k]=dict(names=ns,valid=r['valid'])
            if not r['valid']:continue
            assert len({arms[n]['k'] for n in ns})==1
            vals=[arms[n]['M'] for n in ns]
            if field=='squares':v['M']=cross(vals,cold);continue
            a,b=[arms[n] for n in ns];L=paths[ns[0]]['L']
            v.update(joint(*(paths[n] for n in ns),cold))
            v['M']=vals[1]-vals[0]
            v['g_end']=[y-x for x,y in zip(a['bound'],b['bound'])]
            v['dt_end']=[min(y,L)-min(x,L) for x,y in zip(a['end'],b['end'])]
            v['dt_E']=b['duration']-a['duration']
            assert abs(sum(v['near'])-(e['arms'][ns[1]]['ten'][6]-e['arms'][ns[0]]['ten'][6]))<=1e-9
            assert v['range'][0]-1e-9<=r['G']<=v['range'][1]+1e-9
    return dict(arms=arms,groups=groups,forecast_steps=total,labels_read=False,arrays={})

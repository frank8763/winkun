"""T1262. E estimates only return; D risk decisions are never overwritten."""
from t1178_control import *
from t1240_response import extract,resource
from t1243_geometry import forward
from t1252_scan import cold_terms,main_terms,cross
from t1253_shape import mmap
from t1246_cross import save
import math,numpy as np
D0=R/'t1260_chord_residual'
I=R/'t1259_inertia_projection'
P=R/'t1252_scan_clock'
B=R/'t1245_history_slip'
A=R/'t1261_order_compatibility'
def interval(a,b):
    lo,hi=0.,1.
    s=np.zeros(len(a)+1);s[0]=1.
    for j,(x,y) in enumerate(zip(a.tolist(),b.tolist()),1):
        for u,v in zip(x,y):
            if u<=0 and v<=0:return s
            if u<=0:lo=max(lo,-u/(v-u))
            if v<=0:hi=min(hi,u/(u-v))
        if hi<=lo:break
        s[j]=hi-lo
    return s

def prefix(a,b,device):
    import torch as t
    x,y=[t.as_tensor(np.array(z),device=device,dtype=t.float64) for z in (a,b)]
    delta=y-x
    root=-x/t.where(delta!=0,delta,1.)
    low=t.where(delta>0,root,t.where((delta==0)&(x<=0),1.,0.)).clamp(0,1)
    high=t.where(delta<0,root,1.).clamp(0,1)
    left=t.cummax(low.amax(1),0).values;right=t.cummin(high.amin(1),0).values
    return t.cat([x.new_ones(1),(right-left).relu()])

def fixtures():
    cases=[]
    for a,b,target in [([[1,1],[0,1]],[[1,1],[0,1]],[1,1,0]),
                       ([[-1,1],[1,3]],[[3,1],[1,-1]],[1,.75,.5]),
                       ([[1,-1],[1,1]],[[1,3],[-3,1]],[1,.75,0])]:
        x,y=map(np.array,(a,b))
        s=interval(x,y);r=prefix(x,y,'cpu').numpy()
        assert np.array_equal(s,r) and s.tolist()==target
        cases.append(s.tolist())
    return cases

def readout(job,cold):
    q,p,goal,prev,actions,gd,gi,case=job
    L=len(gd)
    if cold:
        s=interval(gd,gi)
        w=cold_terms(q,p,goal,prev,actions,False)
        y=w*s[:-1,None];y[:,5]=12*np.diff(s);y[:,9]=w[:,9]*s[1:]
        ten=[math.fsum(z) for z in y.T];clock=math.fsum(s[:-1])
    else:
        import torch as t
        st=prefix(gd,gi,'cuda')
        w=main_terms(q,p,goal,prev,actions,False)
        raw=t.as_tensor(w,dtype=t.float64,device='cuda')
        y=raw*st[:-1,None];y[:,5]=-12*(st[:-1]-st[1:]);y[:,9]=raw[:,9]*st[1:]
        assert y.is_cuda and t.isfinite(y).all()
        ten=y.sum(0).tolist();clock=float(st[:-1].sum());s=st.cpu().numpy()
    assert w.shape==(L,10) and s[0]==1. and s[-1]>=0. and np.all(s[:-1]>=s[1:])
    assert abs(ten[5]+12*(1-s[-1]))<1e-9
    stop=case['stop'];hit=case['event']!='none'
    original=w[:stop].copy()
    if hit:original[-1,5]=-12.;original[-1,9]=0.
    assert np.max(abs(original.sum(0)-case['ten']))<=1e-9
    return dict(G=math.fsum(ten),ten=ten,duration=clock,hit=1-float(s[-1]),ticks=L,
        mass_steps=int(np.count_nonzero(-np.diff(s)>1e-10))),s[1:].copy()

def worker(jobs,cold,out):
    tr,base=[mmap(v/'FORECAST_TRACE.npy') for v in (D0,I)]
    rows={}
    for j,(n,k,f,r,b,actions,people) in enumerate(jobs):
        if j%10==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as fd:hist,act,ids=extract(fd,k,cold)
        assert ids==r['ids']==b['ids'] and act.astype('f4').tolist()==actions[0] and len(actions)==18-k
        pos=r['start'];L=r['length']
        assert pos==b['start'] and L==b['length']==100*(18-k)
        z=tr[pos:pos+L];q=np.vstack((z[:,:13],r['last']))
        raw=(q,forward(people,L,cold),10*hist[-1,51:53],hist[-1,117:119],actions,
                 z[:,13:15].copy(),base[pos:pos+L,13:15].copy(),r['case'])
        rows[n]=readout(raw,True) if cold else raw
    return rows

def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    d,i,p,b=[load(v/'FORECAST.json') for v in (D0,I,P,B)]
    assert not any(v['labels_read'] for v in (d,i,p,b))
    for v in (d,i,p,b):verify(v['arrays'])
    jobs=[];arms={}
    for n,(k,f) in sorted(src['tasks'].items()):
        a,z,h=[v['records'][n] for v in (d,i,p)];r=b['predictions'][n]
        assert a['ids']==z['ids']==h['ids']==r['ids'] and a['valid']==z['valid']==h['valid']
        arms[n]=dict(valid=a['valid'],k=k,ids=a['ids'])
        if a['valid']:
            assert a['i']==len(jobs) and a['k']==k==z['k']
            jobs.append((n,k,f,a,z,h['actions'],r['people']))
    rows={n:v for part in parallel(out,role,cold,jobs) for n,v in part.items()}
    assert len(rows)==len(jobs)==610
    seq=[];cursor=0
    for j,(n,k,f,a,*_) in enumerate(jobs):
        if j%24==0:resource(out)
        raw=rows.pop(n);v,s=raw if cold else readout(raw,False)
        assert cursor==a['start']
        arms[n].update(**v,start=cursor,i=j)
        cursor+=len(s);seq.append(s)
    assert cursor==738400 and not rows
    groups={}
    for field in ['orders','registered','squares']:
        group=groups[field]={}
        for key,t in d[field].items():
            names=t['names'];u=group[key]=dict(names=names,valid=t['valid'])
            if not u['valid']:continue
            values=[arms[n]['G'] for n in names]
            u['G']=cross(values,cold) if field=='squares' else values[1]-values[0]
    return dict(arms=arms,groups=groups,arrays=save(out,role+'_SURVIVAL',np.concatenate(seq)),
                labels_read=False,forecast_steps=cursor,policy_queries=0)

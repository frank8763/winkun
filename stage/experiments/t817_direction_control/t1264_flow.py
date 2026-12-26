"""T1264. Joint first moment of survival and endpoint rewards. No label reads."""
from t1263_joint import D0,I,P,B,PRE,extract,forward,mmap,cold_terms,main_terms,cross,resource
from t1246_cross import save
from t1178_control import *
import numpy as np,math
LAST=R/'t1263_coupled_order'
def scalar(x,y):
    weights=[[1.,.5]];l=0.;r=1.
    for a,b in zip(x.tolist(),y.tolist()):
        for d,i in zip(a,b):
            if d<=0 and i<=0:l=r;break
            if d<=0:l=max(l,-d/(i-d))
            if i<=0:r=min(r,d/(d-i))
        length=max(0.,r-l)
        weights.append([length,length*(l+r)/2])
    return np.asarray(weights)
def vector(x,y,device):
    import torch as t
    a,b=[t.tensor(u,dtype=t.float64,device=device) for u in [x,y]]
    h=b-a;cut=a/t.where(h!=0,-h,1.)
    lo=t.where(h>0,cut,t.where((a<=0)&(h==0),1.,0.)).amax(1).clamp(0.,1.).cummax(0).values
    hi=t.where(h<0,cut,1.).amin(1).clamp(0.,1.).cummin(0).values
    return t.cat([a.new_tensor([[1.,.5]]),t.stack(((hi-lo).relu(),.5*(hi.square()-lo.square()).relu()),1)])
def fixtures():
    ans=[]
    for x,y,r in [([[0,1]],[[0,1]],[[0.,0.]]),([[-1,1],[1,3]],[[3,1],[1,-1]],[[.75,.46875],[.5,.25]]),
                  ([[1,-1],[1,1]],[[1,1],[-3,1]],[[.5,.375],[0.,0.]])]:
        a,b=map(np.array,(x,y));z=scalar(a,b)
        assert z[1:].tolist()==r and np.array_equal(z,vector(a,b,'cpu').numpy())
        ans.append(z.tolist())
    return ans
def reduce_arm(raw,cold):
    qs,p,goal,prev,cmd,x,y,refs=raw
    d,i=[(cold_terms if cold else main_terms)(q,p,goal,prev,cmd,False) for q in qs]
    for w,r in zip([d,i],refs):
        v=w[:r['stop']].copy()
        if r['event']!='none':v[-1,5]=-12.;v[-1,9]=0.
        assert np.max(abs(v.sum(0)-r['ten']))<=1e-9
    if cold:
        s,m=scalar(x,y).T
        e=d*s[:-1,None];e[:,9]=d[:,9]*s[1:];e[:,5]=12*np.diff(s)
        f=e+(i-d)*m[:-1,None];f[:,9]=e[:,9]+(i[:,9]-d[:,9])*m[1:]
        ten=[math.fsum(v) for v in f.T];prior=[math.fsum(v) for v in e.T]
    else:
        import torch as t
        s,m=vector(x,y,'cuda').T
        dd,ii=[t.as_tensor(w,device='cuda',dtype=t.float64) for w in [d,i]]
        a=s[:-1,None].expand_as(dd).clone();b=m[:-1,None].expand_as(dd).clone()
        a[:,9]=s[1:];b[:,9]=m[1:]
        Y=dd*a;Z=(a-b)*dd+b*ii
        Y[:,5]=Z[:,5]=-12*(s[:-1]-s[1:])
        assert Z.is_cuda and t.isfinite(Z).all()
        ten=Z.sum(0).tolist();prior=Y.sum(0).tolist()
        e=Y.cpu().numpy();f=Z.cpu().numpy()
    return dict(ten=ten,G=math.fsum(ten),goal=goal.tolist()),np.column_stack([a[:,[0,6]] for a in (d,e,f)]),prior
def worker(jobs,cold,out):
    traces=[mmap(z/'FORECAST_TRACE.npy') for z in (D0,I)]
    result={}
    for j,(n,k,f,dr,ir,cmd,people) in enumerate(jobs):
        if j%8==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as fd:h,act,ids=extract(fd,k,cold)
        assert ids==dr['ids']==ir['ids'] and act.astype('f4').tolist()==cmd[0] and len(cmd)==18-k
        pos=dr['start'];L=dr['length']
        assert pos==ir['start'] and L==ir['length']==100*(18-k)
        slices=[t[pos:pos+L] for t in traces]
        qs=[np.vstack((a[:,:13],b['last'])) for a,b in zip(slices,[dr,ir])]
        raw=(qs,forward(people,L,cold),10*h[-1,51:53],h[-1,117:119],cmd,
             slices[0][:,13:15].copy(),slices[1][:,13:15].copy(),[dr['case'],ir['case']])
        result[n]=reduce_arm(raw,True) if cold else raw
    return result
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    d,i,p,b,e=[load(v/'FORECAST.json') for v in (D0,I,P,B,PRE)]
    for v in (d,i,p,b,e):
        assert not v['labels_read'];verify(v['arrays'])
    jobs=[];arms={}
    for n,(k,f) in sorted(src['tasks'].items()):
        dr,ir,pr=[v['records'][n] for v in (d,i,p)]
        old=e['arms'][n];z=b['predictions'][n]
        assert dr['ids']==ir['ids']==pr['ids']==z['ids']==old['ids'] and dr['valid']==ir['valid']==old['valid']
        arms[n]=dict(valid=old['valid'],k=k)
        if dr['valid']:jobs.append((n,k,f,dr,ir,pr['actions'],z['people']))
    rows={n:v for part in parallel(out,role,cold,jobs) for n,v in part.items()}
    assert len(rows)==len(jobs)==610
    seq=[];total=0
    for j,(n,k,f,dr,ir,*_) in enumerate(jobs):
        if j%24==0:resource(out)
        raw=rows.pop(n);v,arr,prior=raw if cold else reduce_arm(raw,False)
        assert np.max(abs(np.asarray(prior)-e['arms'][n]['ten']))<=1e-9 and dr['start']==total
        assert arr.shape==((18-k)*100,6)
        arms[n].update(**v,start=total,stop=dr['case']['stop'])
        total+=len(arr);seq.append(arr)
    groups={}
    for field in ('orders','registered','squares'):
        g=groups[field]={}
        for k,r in e['groups'][field].items():
            ns=r['names'];v=g[k]=dict(names=ns,valid=r['valid'])
            if not r['valid']:continue
            assert len({arms[n]['k'] for n in ns})==1
            vals=[arms[n]['G'] for n in ns]
            v['F']=cross(vals,cold) if field=='squares' else vals[1]-vals[0]
    return dict(arms=arms,groups=groups,forecast_steps=total,labels_read=False,
                columns=['D_progress','D_near','E_progress','E_near','F_progress','F_near'],
                arrays=save(out,role+'_FLOW',np.concatenate(seq)))

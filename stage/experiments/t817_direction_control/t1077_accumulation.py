"""Disentangle inherited and new errors. All substituted trajectories are hindsight diagnostics."""
import math
import numpy as np
from t1076_model import H,N
from t1074_model import apply,project
from t1071_reader import guard
CASES=('P','early','late','both','range48','coast48')

def ranges(states,cold):
    g=np.array(states[18:25,51:53],dtype=float)*10.
    assert g.shape==(7,2)
    if cold:
        return np.array([math.hypot(*g[0])-math.hypot(*v) for v in g[1:]])
    dist=np.linalg.norm(g,axis=1)
    return dist[0]-dist[1:]

def variants(y,p,g,cold):
    if cold:
        def run(k):
            z=[]
            for i,a in enumerate(p):
                b=a-(p[i-1] if i else 0.)
                if i<6 and k in ('range48','coast48'):b=g[i]-(g[i-1] if i else 0.)
                elif 6<=i<12 and k=='coast48':b=.058*.2
                elif (i<6 and k in ('early','both')) or (6<=i<12 and k in ('late','both')):
                    b=y[i]-(y[i-1] if i else 0.)
                z.append((z[-1] if i else 0.)+b)
            return np.array(z)
        return {k:run(k) for k in CASES}
    late=y[6:12]+p[5]-y[5]
    tail=lambda a:np.r_[a,p[12:]+a[-1]-p[11]]
    from4=lambda a:np.r_[a,p[6:]+a[5]-p[5]]
    return dict(P=p,early=from4(y[:6]),late=tail(np.r_[p[:6],late]),both=tail(y[:12]),
                range48=from4(g),coast48=tail(np.r_[g,g[5]+N[:6]]))

def example(i,path,label,base,new,scene,cold):
    with np.load(path,allow_pickle=False) as z:
        poses=z['poses'][18:31];g=ranges(z['states'],cold)
    assert poses.shape==(13,3)
    if cold:
        x,y,h=poses[0]
        target=np.array([math.cos(h)*(a-x)+math.sin(h)*(b-y) for a,b,_ in poses[1:]])
    else:target=np.asarray(label[:12])
    np.testing.assert_allclose(target,label[:12],atol=1.e-11,rtol=0)
    p=np.array(new['P']['lon'])
    extra=variants(target,p,g,cold)
    curves={k:q[k]['lon'][:12] for k,q in [('B',base),('I',base),('R',new),('T',new)]}
    if scene is None:curves['old']=new['old']['lon'][:12]
    curves.update({k:v[:12].tolist() for k,v in extra.items()})
    out=dict(i=i,y=target.tolist(),curves=curves)
    if scene is not None:
        decisions={}
        for k,lon in extra.items():
            val=project(lon,scene['motion']['pose'],scene['alignment'],cold)
            pred=apply(val,scene)
            assert pred['adjusted'][1]==new['P']['adjusted'][1]
            if k=='P':
                np.testing.assert_allclose(pred['adjusted'],new['P']['adjusted'],rtol=0,atol=1.e-10)
                assert pred['calibrated']==new['P']['calibrated']
            decisions[k]=pred
        out['cases']=decisions
    return out

def calculations(rows,cold):
    assert [q['i'] for q in rows]==list(range(len(rows)))
    y=1000*np.array([q['y'] for q in rows])
    pred={k:1000*np.array([r['curves'][k] for r in rows]) for k in rows[0]['curves']}
    def pair(a,mean=False):
        if cold:
            return np.array([.5*(a[j]+a[j+2]) if mean else a[j+2]-a[j] for j in range(len(a)) if j%4<2])
        u=a.reshape(-1,2,2,12)
        return (u.mean(1) if mean else u[:,1]-u[:,0]).reshape(-1,12)
    def avg(a):
        return math.fsum(float(v) for v in a.ravel())/a.size if cold else float(a.mean())
    def power(z):return avg(z**2)
    def rms(z):return math.sqrt(power(z))
    def transitions(z):
        return dict(late=z[:,6:],within=z[:,6:]-z[:,5:6],step=np.diff(z[:,5:],axis=1),
                    end=z[:,11:],net=z[:,11:]-z[:,5:6])
    def mask(z):return np.where(np.abs(z)<=1.e-6,0,np.sign(z))
    def compute(data,dep):
        actual=pair(data)
        residual=actual-pair(dep['B'])
        correction=pair(dep['P']-dep['B'])
        if cold:
            Q,_=np.linalg.qr(H)
            projection=lambda a:(a@Q)@Q.T
        else:
            projection=lambda a:(H@np.linalg.solve(H.T@H,H.T@a.T)).T
        represent=projection(residual)
        np.testing.assert_allclose(correction,projection(correction),atol=1e-9,rtol=0)
        shape=power(residual-represent);weights=power(represent-correction)
        assert abs(shape+weights-power(residual-correction))<1.e-8
        m=power(residual)
        out=dict(n=len(actual),space=dict(base_mse=m,shape_mse=shape,coefficient_mse=weights,
                represented=1-shape/m,mean_dot=avg(residual*correction),
                positive=int(((residual*correction).sum(1)>0).sum())),results={})
        for k,v in dep.items():
            z=pair(v)
            def split(error):
                a=error[:,5:6];b=error[:,6:]-a
                q=error[:,6:]
                assert abs(power(q)-power(a)-power(b)-2*avg(a*b))<1.e-9
                return dict(inherited=power(a),added=power(b),cross=2*avg(a*b),total=power(q))
            stats={}
            for name,truth in transitions(actual).items():
                p=transitions(z)[name]
                before=transitions(pair(dep['I']))[name]
                valid=mask(truth)!=0
                hit=(mask(p)==mask(truth))&valid
                ref=(mask(before)==mask(truth))&valid
                stats[name]=dict(err=rms(p-truth),direction=int(hit.sum()),support=int(valid.sum()),
                    ties=int((mask(p)==0).sum()),gain=int((hit&~ref).sum()),lost=int((~hit&ref).sum()))
            out['results'][k]=dict(delta=split(z-actual),common=split(pair(v-data,True)),
                late_point=rms((v-data)[:,6:]),motion=stats)
        return out
    full=compute(y,pred)
    gap=pred['range48'][:,:6]-y[:,:6]
    full.update(range_errors=dict(rms=rms(gap),p90=float(np.quantile(abs(gap),.9)),maximum=float(abs(gap).max()),
            at48=rms(gap[:,-1]),pair48=rms(pair(pred['range48']-y)[:,5])))
    if len(y)==192:
        family=[]
        for f in range(24):
            guard()
            where=np.flatnonzero(np.arange(len(y))//8==f)
            g=compute(y[where],{k:v[where] for k,v in pred.items()})
            omit=np.flatnonzero(np.arange(len(y))//8!=f)
            t=compute(y[omit],{k:v[omit] for k,v in pred.items() if k in ('P','B','I','old')})
            def diff(w,k):
                return w['results']['P']['motion']['late']['err']-w['results'][k]['motion']['late']['err']
            family.append(dict(family=f,dot=g['space']['mean_dot'],advantage=diff(g,'B')<0,
                omit_old=diff(t,'old'),omit_B=diff(t,'B'),omit_dot=t['space']['mean_dot']))
        full['families']=family
        full['cohorts']={str(1048+3*j):compute(y[sl],{k:v[sl] for k,v in pred.items()})
                         for j,sl in enumerate([slice(64),slice(64,128),slice(128,192)])}
    return full

def synthetic():
    rng=np.random.default_rng(1077)
    z=rng.normal(size=(36,120))
    p=rng.normal(size=32);y=rng.normal(size=12)
    g=ranges(z,False)
    z[25:]+=1000.
    np.testing.assert_allclose(g,ranges(z,True),atol=1.e-12,rtol=0)
    a,b=[variants(y,p,g,c) for c in (False,True)]
    for k in CASES:np.testing.assert_allclose(a[k],b[k],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(a['early']+a['late']-p,a['both'],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(a['both'][:12],y,atol=1.e-12,rtol=0)
    return dict(past_only_at_48=True,increments=True)

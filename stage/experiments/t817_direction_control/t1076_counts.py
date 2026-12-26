"""Frozen development endpoints. The restart at 4.8 s is diagnostic only."""
import math
import numpy as np
NAMES=('old','B','I','R','T','P')
def metrics(rows,cold):
    assert [x['i'] for x in rows]==list(range(192))
    results={}
    for n,key in enumerate(['1048','1051','1054','all']):
        u=rows if n==3 else rows[n*64:n*64+64]
        o=np.asarray([r['truth'] for r in u],bool)
        y=np.array([r['target'] for r in u])*1000.
        def delta(x):
            if cold:return np.stack([x[i+2]-x[i] for i in range(len(x)) if i%4<2])
            v=x.reshape(-1,2,2,*x.shape[1:])
            return (v[:,1]-v[:,0]).reshape(-1,*x.shape[1:])
        def avg(z):
            if cold:return math.fsum(map(float,np.asarray(z).flatten()))/np.size(z)
            return float(np.mean(z))
        def rms(z):return math.sqrt(avg(z*z))
        def parts(z):
            return dict(full=z,early=z[:,:6],late=z[:,6:],within=z[:,6:]-z[:,5:6])
        true=parts(delta(y))
        base=parts(delta(np.array([r['B']['lon'][:12] for r in u])*1000))
        table={}
        for k in NAMES:
            items=[r[k] for r in u]
            val=np.array([it['lon'][:12] for it in items])*1000.
            err=val-y
            common=(err[::4]+err[2::4])*.5
            other=(err[1::4]+err[3::4])*.5
            if cold:
                common=np.stack([.5*(err[i]+err[i+2]) for i in range(len(u)) if i%4<2])
                allow=np.array([[all(v['components'][j]-v['buffer'][j]>.05+1e-12 for j in (0,1,m,m+1)) for m in (2,4)] for v in items])
            else:
                common=np.vstack([common,other])
                allow=np.asarray([v['calibrated'] for v in items])
            assert allow.tolist()==[v['calibrated'] for v in items]
            assert all(v['adjusted'][1]==r['old']['adjusted'][1] for v,r in zip(items,u,strict=True))
            details={}
            for name,z in parts(delta(val)).items():
                q=true[name];e=z-q
                hit=(np.sign(z)==np.sign(q))&(abs(q)>1.e-6)
                a=z-base[name];b=q-base[name]
                assert abs(avg(e*e)-avg(b*b)-avg(a*a)+2*avg(a*b))<1.e-9
                details[name]=dict(zero=rms(q),err=rms(e),amp=rms(z),direction=int(hit.sum()),
                    support=int((abs(q)>1.e-6).sum()),tie=int((abs(z)<=1.e-6).sum()),
                    aligned=avg(a*b),power=avg(a*a),median=float(np.median(abs(e))),
                    p90=float(np.quantile(abs(e),.9)),better_B=int((np.sum(e**2,1)<np.sum(b**2,1)).sum()) if k!='B' else 0)
            front=np.array([v['components'][2] for v in items])*1000.
            target=np.array([r['front'] for r in u])*1000.
            assert abs(rms(err)**2-rms(common)**2-details['full']['err']**2*.25)<1.e-8
            table[k]=dict(point=rms(err),mean=rms(common),front=avg(abs(np.maximum(0.,front)-target)),
                    raw_front=avg(abs(front-target)),kept=(allow&o).sum(0).tolist(),false=(allow&~o).sum(0).tolist(),
                    exact=int((allow==o).all(1).sum()),periods=details)
        results[key]=dict(n=len(u),truth=o.sum(0).tolist(),table=table)
    return results

def gates(res):
    out={}
    for key in ('1048','1051','1054'):
        t=res[key]['table'];v=t['P']['periods']['full']
        out['joint_'+key]=v['err']<min(v['zero'],t['old']['periods']['full']['err'])
    group=res['all'];t=group['table']
    main=t['P'];p=main['periods'];b=t['B']['periods'];i=t['I']['periods'];old=t['old']
    out.update(overall=p['full']['err']<min(b['full']['err'],i['full']['err']),
        late=p['late']['err']<b['late']['err'],aligned=p['late']['aligned']>0,
        direction=p['late']['direction']>i['late']['direction'],within=p['within']['direction']>i['within']['direction'],
        absolute=main['point']<old['point'],common=main['mean']<old['mean'],front=main['front']<old['front'],
        no_false=not any(main['false']),retain=all(x>0 and 10*y>=9*x for x,y in zip(group['truth'],main['kept'])),
        complete=group['n']==192,unchanged_a=main['kept'][1]==old['kept'][1] and main['false'][1]==old['false'][1])
    return out

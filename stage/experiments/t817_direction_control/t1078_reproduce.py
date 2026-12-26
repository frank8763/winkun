"""S8 verifier. Python >=3.10 and NumPy only. All labelled substitutions are retrospective."""
import json,hashlib
from pathlib import Path
import numpy as np

def forecast(x,m):
    x=np.array(x)
    z=(x[:,1:]-m['norm']['mu'])/m['norm']['sd']
    a=x[:,0:1]*np.c_[np.ones(len(x)),z[:,[0,1,2,3,4,5,26,27,25,22]]]
    n=np.arange(1,33)*.2*.058
    b=np.c_[np.ones(len(x)),z]@np.array(m['level']).T+n
    r=b[:,:12]-n[:12]
    u=(np.c_[r[:,5],r[:,11]-r[:,5]]-m['mu'])/m['sd']
    f=np.c_[np.ones(len(x)),u]
    w=a@m['T']
    h=np.minimum(np.arange(1,33),12)/6.
    curve=np.stack([np.minimum(h,1),np.maximum(0,h-1)])
    return dict(B=b,I=b+a@np.array(m['slope']).T,R=b+np.pad(a@m['R'],((0,0),(0,20)),mode='edge'),
                T=b+w@curve,P=b+(w+f@m['P'])@curve)

def diff(q):
    ids=np.where(np.arange(len(q))%4<2)[0]
    return q[ids+2]-q[ids]

def energy(x):
    return float(np.mean(x*x))

def prediction_metrics(y,p):
    truth=diff(y)
    def periods(x):
        return dict(full=x,late=x[:,6:],within=x[:,6:]-x[:,5:6],net=x[:,11:]-x[:,5:6],step=np.diff(x[:,5:],axis=1))
    ans={}
    for name,a in p.items():
        d=diff(a[:,:12]*1000)
        stats={}
        for k,z in periods(d).items():
            t=periods(truth)[k]
            right=(np.sign(z)==np.sign(t))&(abs(t)>1.e-6)
            stats[k]=[float(np.sqrt(energy(z-t))),int(right.sum())]
        a0=(d-truth)[:,5:6];e=(d-truth)[:,6:]-a0
        ans[name]=dict(errors=stats,carry=energy(a0),extra=energy(e),cross=2*float(np.mean(a0*e)))
        assert abs(energy(a0)+energy(e)+ans[name]['cross']-stats['late'][0]**2)<1.e-8
    return ans

def permission(truth,lower):
    t=np.asarray(truth,dtype=bool)
    z=np.array(lower)>.05+1.e-12
    i=np.flatnonzero(np.arange(len(t))%4<2)
    def swap(a):
        value=a[:,1].astype(int)-a[:,0]
        return value[i]*value[i+2]<0
    good=(t==z).all(1)
    return dict(kept=(z&t).sum(0).tolist(),false=(z&~t).sum(0).tolist(),exact=int(good.sum()),
                real=i[swap(t)].tolist(),hit=i[swap(t)&good[i]&good[i+2]].tolist(),
                fake=i[swap(z)&~swap(t)].tolist())

def geometry(p,lower_input):
    dt=np.arange(1,321)*.02
    def point(info,lon):
        x,y,h=info['origin']
        pose=np.column_stack((lon,info['lateral_yaw']))
        a,b,theta=[np.interp(dt,np.arange(33)*.2,np.r_[0.,w]) for w in pose.T]
        car=x+1j*y+np.exp(1j*h)*(a+1j*b)
        u,v,w,r=np.asarray(info['people']).T[:,:,None]
        q=(u+1j*(v+w*dt)-car)*np.exp(-1j*(h+theta))
        dist=np.hypot(np.maximum(abs(q.real)-.43,0.),np.maximum(abs(q.imag)-.27,0.))-r
        return [min(*info['past'],dist.min()),info['A']]
    return np.array([point(g,v) for g,v in zip(lower_input,p,strict=True)])

def summary(data):
    out={}
    for tag,panel in data['groups'].items():
        blocks=[forecast(panel['x'][i:i+64],data['weights'][i//64 if tag=='dev' else 3])
                for i in range(0,len(panel['x']),64)]
        pred={k:np.vstack([v[k] for v in blocks]) for k in blocks[0]}
        y=np.array(panel['y'])*1000
        np.testing.assert_allclose(pred['P'],panel['P'],atol=1.e-10,rtol=0)
        m=prediction_metrics(y,pred)
        wheels=np.asarray(panel['wheel'])
        np.testing.assert_allclose(wheels[:,6:,2].cumsum(1),y,atol=1.e-8,rtol=0)
        pairs=diff(wheels[:,12:18].sum(1))
        hit=[int(((pairs[:,k]*pairs[:,2]>0)&(abs(pairs[:,k])>1.e-9)&(abs(pairs[:,2])>1.e-6)).sum()) for k in (0,1)]
        d=diff(y-pred['B'][:,:12]*1000)
        h=np.arange(1,13)/6.
        design=np.stack((h.clip(max=1.),(h-1.).clip(min=0.)),axis=1)
        z=np.linalg.lstsq(design,d.T,rcond=None)[0].T@design.T
        item=dict(motion=m,command_wheel=hit,representable=1-energy(z-d)/energy(d))
        if tag=='dev':
            item['safety']=permission(panel['truth'],panel['lower'])
        else:
            outbounds={}
            raw=np.diff(pred['P'],axis=1,prepend=0.)
            observed=np.diff(y/1000,axis=1,prepend=0.)
            for key in ('P','early','late','both','range48','coast48'):
                a=raw.copy()
                if key in ('early','both'):a[:,:6]=observed[:,:6]
                if key in ('late','both'):a[:,6:12]=observed[:,6:12]
                if key in ('range48','coast48'):a[:,:6]=np.diff(panel['range'],axis=1,prepend=0.)
                if key=='coast48':a[:,6:12]=.058*.2
                lo=geometry(a.cumsum(1),panel['geometry'])
                np.testing.assert_allclose(lo,panel['lower'][key],atol=1.e-9,rtol=0)
                outbounds[key]=permission(panel['truth'],lo)
            item['safety']=outbounds
        out[tag]=item
    return out

def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():compare(v,b[k])
    elif isinstance(a,list):
        for v,w in zip(a,b,strict=True):compare(v,w)
    elif isinstance(a,float):assert abs(a-b)<1.e-7
    else:assert a==b

if __name__=='__main__':
    assert __debug__
    root=Path(__file__).resolve().parent
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split('  ')
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    out=summary(json.loads((root/'inputs.json').read_text()))
    compare(out,json.loads((root/'expected.json').read_text()))
    print(json.dumps(out,indent=2))
    print('PASS | 192 development + 128 retrospective starts | frozen only')

"""S9. Run with Python >=3.10 and NumPy. No optimizer, simulator, or network."""
import json,hashlib
from pathlib import Path
import numpy as np

def linear(x,m):
    return (x-m['mx'])/m['sx']@m['coef']+m['bias']
def pair(a):
    i=np.flatnonzero(np.arange(len(a))%4<2)
    return a[i+2]-a[i]
def rms(a):return float(np.sqrt(np.mean(np.square(a))))
def arm(a,obs):
    p=a>.05+1.e-12
    ok=(p==obs).all(1)
    def swap(z):
        q=z[:,0].astype(int)-z[:,1]
        i=np.flatnonzero(np.arange(len(q))%4<2)
        return i[q[i]*q[i+2]==-1]
    s=swap(obs);v=swap(p)
    return dict(kept=(p&obs).sum(0).tolist(),false=(p&~obs).sum(0).tolist(),
        lost=np.flatnonzero(obs[:,0]&~p[:,0]).tolist(),unsafe=np.flatnonzero(~obs[:,0]&p[:,0]).tolist(),
        swap=s[ok[s]&ok[s+2]].tolist(),fake=sorted(set(v.tolist())-set(s.tolist())))
def project(g,x):
    # Input longitudinal knots in millimetres. Other geometry in metres.
    t=np.arange(1,321)/50.
    a,b,h=g['origin']
    knots=np.column_stack([np.r_[x/1000,x[-1]/1000+np.array(g['tail'])],g['lateral_yaw']])
    u,v,w=[np.interp(t,np.arange(33)/5.,np.r_[0.,z]) for z in knots.T]
    car=complex(a,b)+np.exp(1j*h)*(u+1j*v)
    q,r,s,d=np.asarray(g['people']).T[:,:,None]
    local=(q+1j*(r+s*t)-car)*np.exp(-1j*(h+w))
    gap=np.maximum(0.,abs(local.real)-.43)+1j*np.maximum(0.,abs(local.imag)-.27)
    return [min(g['past'],float(np.min(abs(gap)-d))),g['A']]
def report(a,y):
    d=pair(a);v=pair(y)
    def part(p,q):
        s=lambda z:np.where(abs(z)<=1e-6,0,np.sign(z))
        return [rms(p-q),int((s(p)*s(q)>0).sum()),rms(q)]
    return dict(full=part(d,v),late=part(d[:,6:],v[:,6:]),
                within=part(d[:,6:]-d[:,5:6],v[:,6:]-v[:,5:6]),point=rms(a-y))
def replay(data):
    tables={}
    for name,p in data['groups'].items():
        x=np.asarray(p['input']);y=np.asarray(p['labels']);target=y[:,:,0].cumsum(1)
        stages={};future={};proxy=[]
        for start in range(0,len(x),64):
            fold=data['weights'][start//64 if name=='dev' else 3]
            sl=slice(start,start+64);feat=x[sl]
            z=linear(feat,fold['direct']).reshape(64,12,5)
            np.testing.assert_allclose(z[:,:,1],z[:,:,2]+z[:,:,3],rtol=0,atol=1e-9)
            np.testing.assert_allclose(z[:,:,0],z[:,:,1]+z[:,:,4],rtol=0,atol=1e-9)
            proxy.append(z)
            stages.setdefault('Direct',[]).append(z[:,:,0].cumsum(1))
            for k,ms in fold['models'].items():
                step=12//len(ms);q=feat[:,data['keep']] if k=='Blind' else feat
                parts=[linear(q,m).reshape(64,step,-1)[:,:,0] for m in ms]
                stages.setdefault(k,[]).append(parts[0] if step==12 else np.c_[parts[0],parts[1]+parts[0][:,-1:]])
            for k,ms in fold['short'].items():
                j=int(k);f=np.asarray(p['later'][k]['x'])[sl];h=np.asarray(p['later'][k]['progress'])[sl]
                z=linear(f,ms['Multi']).reshape(64,12-j,3)[:,:,0]
                future.setdefault(k,[]).append(np.c_[h,z+h[:,-1:]])
        v={k:np.vstack(arr) for k,arr in stages.items()};z=np.vstack(proxy)
        np.testing.assert_allclose(v['Multi'],p['check_mm'],rtol=0,atol=1e-7)
        ans={'motion':{},'short':{},'proxy':{}}
        for col,key in enumerate(('X','W','D','C','E')):
            err=z[:,:,col]-y[:,:,col]
            ans['proxy'][key]=[rms(err),rms(pair(err[:,6:].sum(1))),rms(pair(y[:,6:,col].sum(1)))]
        truth=np.array(p['truth'],bool)
        for k,r in v.items():
            a=np.array([project(g,w) for g,w in zip(p['geometry'],r,strict=True)])
            ans['motion'][k]=dict(**report(r,target),safety=arm(a,truth))
            if k=='Multi':np.testing.assert_allclose(a,p['score'],rtol=0,atol=1e-9)
        for k,arr in future.items():
            j=int(k);r=np.vstack(arr);a=np.array([project(g,w) for g,w in zip(p['geometry'],r,strict=True)])
            np.testing.assert_allclose(a,p['later'][k]['score'],rtol=0,atol=1e-9)
            d=pair(r[:,j:]-r[:,j-1:j]);t=pair(target[:,j:]-target[:,j-1:j])
            ans['short'][k]=dict(response=rms(d-t),zero=rms(t),direction=int(((d*t>0)&(abs(d)>1e-6)&(abs(t)>1e-6)).sum()),
                    end=rms(pair(r[:,-1]-target[:,-1])),safety=arm(a,truth))
        if 'substitution' in p:
            ans['substitution']={}
            for key,vals in p['substitution'].items():
                a=np.asarray(vals)
                np.testing.assert_allclose(a[:,-1]-a[:,0],np.sum(p['effects'][key],axis=1),atol=1e-8,rtol=0)
                ans['substitution'][key]=[arm(np.c_[u/1000,np.array(p['score'])[:,1]],truth) for u in a.T]
        tables[name]=ans
    return tables
if __name__=='__main__':
    assert __debug__
    root=Path(__file__).resolve().parent
    for row in (root/'SHA256SUMS').read_text().splitlines():
        sha,name=row.split()
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    print(json.dumps(replay(json.loads((root/'inputs.json').read_text())),sort_keys=True,allow_nan=False))

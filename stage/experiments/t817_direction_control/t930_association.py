"""Post-hoc only. Recover the actor's one choice and audit against logged positions."""
from t930_crowd import *
import t928_forecast as f
from types import SimpleNamespace
root=fixed.RUNS/'t930_association'
def inspect():
    import torch as T
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    model=f.network(T,'pred',read(frozen.train/'fit/RESULT.json')['weights'])
    actor=f.network(T,'act',read(frozen.train/'learn2/RESULT.json')['NN']['actor'])
    ep=OUT/'measure/slot2/2'
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
    q=SimpleNamespace(sensor=l.policy.Risk());hist=f.History()
    rows=[];choice=None
    with np.load(ep/'trace.npz') as z,T.no_grad():
        for i,x in enumerate(z['states']):
            guard();q.packet=x;risk=q.sensor(x);obs=hist.read(q)
            if not obs or risk<.1:continue
            xx,yy,yaw=z['poses'][i]
            rot=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
            centers=a[i*100-1,7:].reshape(5,2)
            options=[]
            for pos,rel,v,mat in obs:
                delta=model(T.from_numpy(v)).numpy().reshape(3,2)
                path=rel+delta
                dist=np.linalg.norm(centers-([xx,yy]+rel@rot),axis=1)
                j=int(dist.argmin())
                options.append(dict(min_m=float(np.linalg.norm(path,axis=1).min()),rel=rel.tolist(),path=path.tolist(),match_m=float(dist[j]),who=j if dist[j]<.015 else None))
            sel=min(options,key=lambda item:item['min_m'])
            if choice is None:
                feat=np.r_[sel['rel'],np.ravel(sel['path'])]
                feat[1::2]*=1 if feat[1]>=0 else -1
                shift=np.tanh(actor(T.from_numpy(np.tanh(feat/1.5))).numpy())*[3.2,.32]
                expected=end('audit')['rows'][2]
                assert i*.2==expected['first']
                np.testing.assert_allclose(shift,expected['shift'],rtol=0,atol=1e-12)
                choice=dict(t=i*.2,selected=sel,shift=shift.tolist())
            rows.append(dict(t=i*.2,options=options,nearest=sel['who']))
    later=[r for r in rows if r['t']>=53]
    return dict(first=choice,from53_valid=len(later),tracks2=sum(any(v['who']==2 for v in r['options']) for r in later),nearest2=sum(r['nearest']==2 for r in later),rows=rows)
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=inspect();root.mkdir();write(root/'DETAIL.json',result)
        t.receipt([Path(__file__),OUT/'LOCAL_READBACK.json',root/'DETAIL.json'],root/'LOCAL_READBACK.json')
        print({k:v for k,v in result.items() if k!='rows'})

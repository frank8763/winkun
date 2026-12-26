"""Descriptive checks on the locked training packets. No outcome-based window selection."""
from t982_verify import *
def describe():
    import torch as T
    T.set_num_threads(1)
    fit=s.end('fit')
    prior=read(s.TRAIN/'score/RESULT.json')['rows']
    outputs={};frames=[];action=[];common=[]
    for i in range(48):
        guard();slot,j=plan.old.LOC['measure'][i]
        with np.load(s.TRAIN/'measure'/f'slot{slot}'/str(j)/'trace.npz',allow_pickle=False) as z:
            frames.append(z['states'].astype('f8'));action.append(z['actions'])
        for k in (1,3):
            a,b=[prior[i+48*l] for l in (k,k+1)]
            common.append(float(np.linalg.norm(np.subtract(a['action'],b['action']))))
    for arm in plan.ARMS:
        pars=s.state() if arm=='frozen' else fit['models'][arm]['state']
        m=s.net.make(T,pars).eval();out=[]
        with T.no_grad():
            for k,x in enumerate(frames):
                guard();v=s.net.forward(T,m,T.tensor(x[:,None,:]))[:,0].numpy()
                if arm=='frozen':assert np.array_equal(np.tanh(v).astype('f4'),action[k])
                out.append(np.tanh(v))
        outputs[arm]=out
    desc={}
    for a,b in [('centered','measured'),('centered','reward'),('centered','frozen'),('measured','reward'),('reward','frozen')]:
        diffs=[x-y for x,y in zip(outputs[a],outputs[b])]
        def stat(values):
            z=np.stack(values)
            return dict(n=len(z),mean=z.mean(0).tolist(),median_abs=np.median(abs(z),axis=0).tolist(),
                        median_l2=float(np.median(np.linalg.norm(z,axis=-1))),drive_up=int((z[:,0]>0).sum()))
        desc[a+'-'+b]=dict(reset=stat([v[0] for v in diffs]),fork=stat([v[5] for v in diffs]),
             path=stat([row for v in diffs for row in v]))
    return dict(training_centers=48,exploration_l2_median=float(np.median(common)),contrasts=desc)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.cal.resource()
        result=describe();write(REPORT/'FIXED_HISTORY.json',result)
        for c,v in result['contrasts'].items():print(c,[(k,round(r['median_l2'],7),r['drive_up'],r['n']) for k,r in v.items()])
        print(result['exploration_l2_median'])

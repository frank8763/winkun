"""Synthetic JSON, geometry strata, robust solve and paired-statistics checks."""
import numpy as np

import t986_memory as old
import t999_head as frozen
import t1002_probe as memory
import t1004_risk_readout as p


def exercise(folder,write,read,guard):
    rng=np.random.default_rng(2026121604)
    state={key:rng.normal(scale=.07,size=shape) for key,shape in zip(old.KEYS,old.SHAPES,strict=True)}
    params=old._initial(state)
    flat=np.concatenate([w.ravel() for w in params]).tolist()

    def sample():
        result=[]
        for i in range(192):
            raw=rng.uniform(-.35,.8,(6,120))
            front,rear=i%4//2,i%2
            sign=(-.07,.11,.09,-.095)[i%4] if i//4%3 else (.04,.10,.07,.09)[i%4]
            result.append(dict(x=raw,key=f'L{i:02d}',crossing=[5.-.2*front,6.-.3*rear],
                    actions=[[-.25,.16],[.25,.16]],prefix=.1,
                    cost=[.5+sign/2,.5-sign/2],safe=[sign<0,sign>0],center=bool(i%3)))
        return result
    train,test=sample(),sample()
    observations,actions=memory.arrays(train)
    spec=dict(models=list(p.MODES),final=[flat]*12,folds=[
       dict(fold=f,test=[i for i in range(192) if i//4%6==f],
            train=[i for i in range(192) if i//4%6!=f]) for f in range(6)])
    spec['endpoints']=[frozen.scalar(params,observations,actions,n,'cpu')[0].tolist() for n in p.MODES]
    write(folder/'WEIGHTS.json',spec)
    spec=read(folder/'WEIGHTS.json')
    reference=[dict(side=side,fold=f,task='risk',name='history_h',
                    train=[i for i in range(192) if i//4%6!=f and i%4//2==side],
                    coef=rng.normal(0.,1.,24).tolist())
               for side in (0,1) for f in range(6)]
    a=p.run(train,test,spec,reference,False,guard)
    b=p.run(train,test,spec,reference,True,guard)
    write(folder/'CHECK.json',a)
    error=p.compare(read(folder/'CHECK.json'),b)
    assert a['solves']==144
    for side in p.SIDES:
        z=a['summary'][side]
        assert z['raw_n']==z['active_n']==96
        assert len(z['reverse']['ids'])==64 and len(z['same']['ids'])==32
        assert z['reverse']['arms']['zero']['both']==z['same']['arms']['zero']['both']==0
        assert len(z['reverse']['leave_one_layout'])==32
        assert z['reverse']['bootstrap_n']==2000

    # Known perfect correction in the reverse cases, with no change to same cases.
    d=memory.physical(test,False)
    indices=np.flatnonzero(d['side']==0)
    rr=np.intersect1d(indices,d['reverse'])
    ss=np.intersect1d(indices,d['same'])
    forecast=d['delta'].copy()
    baseline=forecast.copy()
    baseline[d['right'][rr]]*= -0.5
    pred=dict(state=baseline,history=baseline,bounded=forecast,zero=np.zeros(192))
    draws=np.random.default_rng(p.SEED).integers(0,48,size=(2000,48))
    reverse,same=p.detail(rr,d,pred,draws,False),p.detail(ss,d,pred,draws,False)
    assert all(p.decision(reverse,same).values())
    assert len(reverse['gained'])==64 and len(same['kept'])==32
    assert reverse['arms']['bounded']['rmse']==0.
    broken=dict(pred,bounded=pred['bounded'].copy())
    broken['bounded'][d['right'][ss]]*= -1
    assert not p.decision(reverse,p.detail(ss,d,broken,draws,False))['same_retention']

    x=np.zeros((24,24));x[:,0]=1.
    y=np.zeros(24);y[0]=10.
    for cold in (True,False):
        coef=p.fit(x,y,cold,guard)
        assert 0.<coef[0]<.01 and not np.count_nonzero(coef[1:])
    return dict(synthetic_pass=True,solves=a['solves'],maximum=error,known_reversal_recovery=64,
                known_same_retention=32,verifies_outlier_resistance=True,actor_updates=0)

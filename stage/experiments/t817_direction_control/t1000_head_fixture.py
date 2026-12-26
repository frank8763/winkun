"""Synthetic JSON regression from loading through fold outputs and paired summary."""
import json

import numpy as np
import t986_memory as memory
import t999_head as sealed
from t1000_head_check import MODES, actual_edges, cases, compare, compute, load_prediction


def exercise(folder, write, read, guard):
    rng = np.random.default_rng(1000)
    state = {k:rng.normal(scale=.07,size=shape) for k,shape in zip(memory.KEYS,memory.SHAPES,strict=True)}
    params = memory._initial(state)
    flat = np.concatenate([p.ravel() for p in params]).tolist()
    rows = []
    for i in range(192):
        target = -.08 if i%4<2 else .08
        rows.append(dict(key=f'L{i:02d}',prefix_min=.06,x=rng.uniform(-.25,.75,(6,120)),
            a=[[-.3,0.1],[.22,0.1]],cost=[.5+target/2,.5-target/2],safe=[target<0,target>0]))
    center = [i%3==0 for i in range(192)]
    raw = np.stack([r['x'] for r in rows])
    packets = np.concatenate([1.-raw[:,:,:48],raw[:,:,48:57],raw[:,:,117:119]],axis=-1)
    actions = np.array([r['a'] for r in rows])
    coverage = actual_edges(rows)

    def pair_count(column, edge_list):
        count = 0
        for eid in edge_list:
            for j in sealed.EDGES[eid%4]:
                i = 4*(eid//4)+j
                a,b = rows[i]['cost']
                if not(abs(column[i])>sealed.EPS and (a-b)*column[i]>0.):
                    break
            else:
                count+=1
        return count

    data = dict(arms=list(MODES),models=list(MODES),prediction=[],endpoints=[],metrics={},safety={},
                coverage=coverage,final=[flat]*12,folds=[
                    dict(fold=f,test=[i for i in range(192) if i//4%6==f]) for f in range(6)])
    for mode in MODES:
        guard()
        y,_ = sealed.scalar(params,packets,actions,mode,'cpu')
        pred = y[:,0]-y[:,1]
        data['endpoints'].append(y.tolist())
        data['prediction'].append(pred.tolist())
        data['metrics'][mode] = {n:dict(correct=pair_count(pred,coverage[n+'_edges'])) for n in ('reverse','same')}
        low = [i for i,r in enumerate(rows) if r['safe']==[True,False]]
        data['safety'][mode] = dict(flip_low=dict(ids=low,correct=sum(float(pred[i])<-sealed.EPS for i in low)))
    assert len(coverage['reverse_edges'])==len(coverage['same_edges'])==96
    path = folder/'FIXTURE.json'
    write(path,data)
    assert type(read(path)['prediction'][0]) is list
    for _ in range(2):
        try:
            sealed.compute(rows,read(path),False,guard,'cpu')
        except TypeError as error:
            assert str(error)=="only integer scalar arrays can be converted to a scalar index"
        else:
            raise AssertionError('T999 failure not reproduced')

    a = compute(path,rows,center,False,guard)
    b = compute(path,rows,center,True,guard)
    out = folder/'FIXTURE_RESULT.json'
    write(out,a)
    assert read(out)==a
    maximum = compare(read(out),b)
    assert a['prefixes']==384 and a['predictions']==768

    # All ground-truth reversals are supported by memory, then inverted by the direct path.
    truth=np.array([r['cost'][0]-r['cost'][1] for r in rows])
    pieces=np.column_stack((-2*truth,truth,np.zeros((192,2))))
    normalized=load_prediction(path)
    normalized['prediction']=np.stack([-truth]*2)
    hand = dict(terms={m:pieces.tolist() for m in MODES},summary={
        m:dict(terms=dict(memory=dict(reverse_order=96)),only_low_interaction=96) for m in MODES})
    c=cases(rows,normalized,hand,center,False)
    assert c==cases(rows,normalized,hand,center,True)
    assert len(c['history']['removed'])==len(c['history']['opposed'])==96
    assert not c['history']['rescued']

    # Check refusal at the three distinct seams without changing the fixture.
    checks=[]
    for name in ('shape','nonfinite','index'):
        bad=read(path)
        if name=='shape':
            bad['prediction']=[p[:-1] for p in bad['prediction']]
        elif name=='nonfinite':
            bad['prediction'][0][0]='nan'
        else:
            bad['coverage']['reverse_edges'][0]=192
        invalid=folder/(f'INVALID_{name.upper()}.json')
        invalid.write_text(json.dumps(bad,allow_nan=False))
        try:
            compute(invalid,rows,center,False,guard)
        except (ValueError,AssertionError) as error:
            if name in ('shape','nonfinite'):
                assert isinstance(error,ValueError) and name in str(error)
            else:
                assert str(error)=='reverse_edges'
            checks.append(name)
        else:
            raise AssertionError(f'invalid {name} accepted')
    return dict(archived_failure_reproduced=2,synthetic_prefixes=384,synthetic_risk_outputs=768,
                known_cancellation=96,reverse=96,same=96,maximum=maximum,rejected=checks,
                physical=0,fit=0,optimizer_steps=0,actor_updates=0)

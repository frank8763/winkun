"""Reconstruct the fixed training objective and recorded grouped validation errors without solving."""
import numpy as np
def inspect(development,archive,original,candidate):
    rows=development
    assert len(rows)==576
    assert all((r['batch'],r['index'])==divmod(i,192) for i,r in enumerate(rows))
    x=np.array([r['x'] for r in rows])
    y=np.array([r['gaps'] for r in rows]).reshape(-1,4)
    a,b,c,d=y.T
    small=np.minimum(a,b);large=np.minimum(c,d)
    h=np.array([a<=b,a>b,c<=d,c>d],dtype=float).T*[1,1,-1,-1]
    measured=small-large
    delta=np.clip(1-small*10,0,1)-np.clip(1-large*10,0,1)
    np.testing.assert_allclose(archive['truth'],delta,atol=1.e-12)
    valid=abs(delta)>=.01;switch=(a<=b)!=(c<=d)
    out={};decisions={}
    for key,w in [('split',original),('joint',candidate)]:
        z=np.clip((x-w['mean'])/w['scale'],-4,4)
        left,right=np.triu_indices(21)
        features=np.column_stack((np.ones(len(z)),z,z[:,left]*z[:,right]))
        beta=np.array(w['coef'])
        p=features@beta
        diff=(p*h).sum(1)
        gap=diff-measured
        slack=np.where(valid,np.maximum(0,.001-np.sign(measured)*diff),0)
        squares=dict(clearance=float(np.sum((p-y)**2)),contrast=float(gap@gap),hinge=float(slack@slack),
                     ridge=float(.576*np.sum(beta[1:]**2)))
        slope=p-y
        if key=='joint':slope=slope+(gap-np.sign(measured)*slack)[:,None]*h
        grad=features.T@slope
        grad[1:]+=.576*beta[1:]
        assert np.max(np.abs(grad))<1.e-7
        pred=np.array(archive[key])
        correct=(pred*delta>0)&(abs(pred)>1.e-12)&valid
        decisions[key]=correct
        scores={}
        for name,mask in [('all',np.full(576,True)),('switch',switch),('same',~switch)]:
            err=pred[mask]-delta[mask]
            v=archive['dev'][name][key]
            np.testing.assert_allclose([np.mean(abs(err)),np.sqrt(np.mean(err**2))],[v['mae'],v['rmse']],atol=1.e-10)
            assert [int(mask.sum()),int((mask&valid).sum()),int((correct&mask).sum())]==[v['n'],v['active'],v['correct']]
            scores[name]=v
        out[key]=dict(parts=squares,total=sum(squares.values()),gradient=float(np.max(abs(grad))),positive_slack=int((slack>0).sum()),
            gap_rmse_mm=float(np.mean(gap**2)**.5*1000),oof=scores)
    out['gained']=np.flatnonzero(decisions['joint']&~decisions['split']).tolist()
    out['lost']=np.flatnonzero(~decisions['joint']&decisions['split']).tolist()
    assert out['joint']['total']<=out['split']['total']+1.e-9
    return out


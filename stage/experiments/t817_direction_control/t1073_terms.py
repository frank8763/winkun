"""Descriptive decomposition only. No new fit, threshold, control input or launch."""
import numpy as np
from t1072_residual import design
from t1071_reader import ROOT, guard, read

GROUPS = {'vehicle_action':list(range(10))+[23,24,25], 'goal_yaw':list(range(10,16)),
          'side_front':[16,17,19,21], 'rear':[18,20,22], 'increments':[26,27,28]}


def terms(x, w, k, actual, prediction):
    assert sorted(sum(GROUPS.values(), [])) == list(range(29))
    low = np.flatnonzero(np.arange(len(x))%4<2)
    dx = (x[low+2]-x[low])/np.asarray(w['scale'])
    assert dx.shape==(32,29)
    truth = (actual[low+2]-actual[low])*1000
    fitted = (prediction[low+2]-prediction[low])*1000
    mat = np.array(w['weights'][k])[0,:12,1:]
    values = {name:1000*(dx[:,ids] @ mat[:,ids].T) for name,ids in GROUPS.items()}
    np.testing.assert_allclose(sum(values.values()),fitted,atol=1e-9,rtol=0)
    out = []
    for n,i in enumerate(low):
        direction = float(fitted[n]@truth[n])
        out.append(dict(i=int(i),true=truth[n].tolist(),pred=fitted[n].tolist(),
                        last={key:float(z[n,-1]) for key,z in values.items()},
                        aligned=direction>0,group_dot={key:float(z[n]@truth[n]) for key,z in values.items()}))
    return out


def summarize(rows):
    y = np.array([v['true'] for v in rows])
    p = np.array([v['pred'] for v in rows])
    return dict(n=len(rows), positive_projection=sum(r['aligned'] for r in rows),
        last_true_rms=float(np.sqrt(np.mean(y[:,-1]**2))),
        last_pred_rms=float(np.sqrt(np.mean(p[:,-1]**2))),
        last_rmse=float(np.sqrt(np.mean((p[:,-1]-y[:,-1])**2))),
        projections={k:float(sum(r['group_dot'][k] for r in rows)/np.sum(y*y)) for k in GROUPS},
        total_projection=float(np.sum(p*y)/np.sum(y*y)))


def report(data):
    by={r['i']:r for r in data}
    out={'all':summarize(data), 'rows':data}
    for name,mask in [('controller',4),('front_level',32),('mirror',1)]:
        pairs=[(v,by[i+mask]) for i,v in by.items() if not i&mask]
        assert len(pairs)==16
        def flip(u,v,key):
            return float(np.dot(u[key],v[key]))<0
        hits=[(flip(u,v,'true'),flip(u,v,'pred')) for u,v in pairs]
        out[name]=dict(change=sum(a for a,b in hits),detected=sum(a and b for a,b in hits),
            false=sum(b and not a for a,b in hits),total=len(hits),
            levels=[summarize([v for i,v in by.items() if bool(i&mask)==t]) for t in [False,True]])
    return out


def panel(root,p,records,variants,frozen):
    loc={r['key']:ROOT/r['source'] for r in read(root/'score/RESULT.json')['rows'] if r['arm']=='unbraked'}
    xx=[]
    for i,entry in enumerate(p):
        guard()
        with np.load(loc[f'L{i:02d}']/'trace.npz',allow_pickle=False) as z:
            x=z['states'][:19]
        xx.append(design(x,entry['alignment'],entry['design'],True))
    y=np.array([r['target'][0] for r in records])[:,:,0]
    return {k:report(terms(np.array(xx),frozen,k,y,np.array([v['longitudinal'][0][:12] for v in variants[k]])))
            for k in ('direct','paired')}


def development(dev,source):
    x=np.array([r['x'] for r in read(dev/'prefixqr/RESULT.json')])
    y=np.array([r['poses'][0][:12] for r in read(source/'labels/RESULT.json')])[:,:,0]
    summary=read(dev/'solveqr/RESULT.json')
    out={}
    for k in ('direct','paired'):
        pred=np.array([r[k]['lon'][0] for r in summary['rows']])
        results=[]
        for b in range(3):
            sl=slice(64*b,64*b+64)
            r=terms(x[sl],summary['folds'][b]['model'],k,y[sl],pred[sl])
            for item in r:item['i']+=64*b
            results+=r
        out[k]=dict(all=summarize(results),rows=results)
    return out


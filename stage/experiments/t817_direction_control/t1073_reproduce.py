"""Supplement S6. Frozen forecast verification from the observed prefixes only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import t1067_motion as motion
import t1072_residual as response
from t1069_align import align

ROOT = Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def infer(prefix, frozen):
    x=np.zeros((19,120))
    x[:,:56]=np.array(prefix)[:,:56]
    x[:,117:119]=np.array(prefix)[:,56:]
    d=motion.describe(x,False)
    geom=align(x,False)
    prior=motion.previous(d,frozen['old'],frozen['history'],False)
    pr=motion.project(d,frozen['pose'],False,True)
    z=motion.gaps(geom,motion.interp(np.array(pr['pose']),False),False)
    base=motion.decide(dict(value=z,scale=pr['scale']),prior,frozen['margins'])
    base.update(design=d['x'],alignment=geom,reference=prior,motion=pr)
    out=response.forecast(frozen['new'],base,x,False)
    return dict(frozen=base,**out)


def check(group, pred):
    # Open outcome and reference files only after all predictions for both panels exist.
    observed=read(group+'_outcomes.json')
    truth=np.array([[r['arms'][j]['arrive'] and min(r['arms'][j]['gaps'])>=.05
                     for j in (3,2)] for r in observed])
    gap=np.array([[min(r['arms'][j]['gaps']) for j in (3,2)] for r in observed])
    target=np.array([r['target'][0] for r in observed])[:,:,0]
    low=np.flatnonzero(np.arange(64)%4<2)
    ref=read(group+'_expected.json')
    def delta(z):return z[low+2]-z[low]
    def swaps(z):
        q=z[:,1].astype(int)-z[:,0].astype(int)
        return q[low]*q[low+2]==-1
    def rank(z):
        d=z[:,1]-z[:,0]
        return np.where(abs(d)<=1e-9,0,np.sign(d))
    truth_swap=swaps(truth)
    sign=rank(gap)
    for key in ('frozen','direct','paired','shadow'):
        z=np.array([p[key]['adjusted'] for p in pred])
        points=np.array([p[key]['joint'] for p in pred])
        np.testing.assert_allclose(z,ref[key]['bounds'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(points,ref[key]['points'],rtol=0,atol=1e-8)
        allow=z>.05+1e-12
        correct=(allow==truth).all(axis=1)
        both=correct[low]&correct[low+2]
        hit=sign==rank(points)
        status=sign[low]*sign[low+2]
        summary=dict(positive=truth.sum(0).tolist(),kept=(truth&allow).sum(0).tolist(),
                     false=(~truth&allow).sum(0).tolist(),exact=int(correct.sum()),
                     swaps=low[truth_swap].tolist(),caught=low[truth_swap&both].tolist(),
                     fake=low[~truth_swap&swaps(allow)].tolist(),
                     rev_hit=low[(status<0)&hit[low]&hit[low+2]].tolist(),
                     same_hit=low[(status>0)&hit[low]&hit[low+2]].tolist())
        assert summary==ref[key]['counts'],(group,key,summary)
        if key!='shadow':
            lon=np.array([p[key]['motion']['pose'][0] for p in pred])[:,:12,0] if key=='frozen' else np.array([p[key]['longitudinal'][0][:12] for p in pred])
            rmse=1000*np.sqrt(np.mean((delta(lon)-delta(target))**2))
            np.testing.assert_allclose(rmse,ref[key]['response_rmse_mm'],rtol=0,atol=1e-7)
        print(group,key,summary)
    assert all(p['frozen']['calibrated'][1]==p['paired']['calibrated'][1] for p in pred)


if __name__=='__main__':
    assert __debug__
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ')
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    params=read('frozen.json')
    panels={g:[infer(x,params) for x in read(g+'_prefix.json')] for g in ('retrospective','independent')}
    for g,predictions in panels.items():
        assert len(predictions)==64
        check(g,predictions)
    print('PASS: 128 prefixes, four methods, two panels. No fitting or simulation.')


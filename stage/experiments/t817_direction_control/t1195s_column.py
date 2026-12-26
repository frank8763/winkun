"""Recover only the absent last coefficient column, using no reference values or outcomes."""
from t1195s_sources import *
import torch as t
def gpu(v):return t.as_tensor(v,dtype=t.float64,device='cuda')
def run():
    out=start('MAIN_COLUMN')
    prev=load(ORIG/'MAIN5.json')
    assert not prev['labels_read'] and not (out/'CHECK_START.json').exists()
    p=prev['predictions'];arms=p['arms'];names=sorted(arms)
    a=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
    feature,=pure('t1098_data.py',['readout'],A=a,XY=np.stack([np.cos(a),np.sin(a)],1))
    basis,=pure('t1098_fit.py',['actionbasis'])
    make,_=pure('t1099_value_r2.py',['make','gap'],actionbasis=basis)
    files={v.parent.name:v for v in (C/'physical').glob('slot*/*/decisions.jsonl')}
    assert sorted(files)==names and len(names)==572
    rows=[]
    for n in names:
        h,u=visible(files[n])
        assert [fingerprint(h),fingerprint(u)]==arms[n]['input'] and u==arms[n]['a']
        rows.append(dict(feature=feature(h),action_normalized=u))
    old=load(R/'t1099_value_r2/model4.json')
    X=make(rows)[1]
    rest=(gpu(X)-gpu(old['center']))@gpu([v[3] for v in old['beta']])
    prior=gpu([arms[n]['terms'] for n in names])
    da=prior[:,3]-prior[:,1];dr=rest-prior[:,3]
    shift=t.stack([t.zeros_like(da),da,da*0,dr,dr*0,dr*0,dr+da,dr,dr+da,dr],1)
    for n,r,d in zip(names,rest.tolist(),shift[:,6:].tolist(),strict=True):
        v=arms[n];v['terms'][1]=v['terms'][3];v['terms'][3]=r
        v['scores']=[q+c for q,c in zip(v['scores'],d,strict=True)]
    blocks=load(PARENT/'CHECK.json')['blocks'];ids={n:i for i,n in enumerate(names)}
    for k,ns in blocks.items():
        v=shift[[ids[n] for n in ns]]
        inds=t.triu_indices(4,4,offset=1,device='cuda')
        delta=v[inds[1]]-v[inds[0]]
        for s,d in zip(SIDES,delta.tolist(),strict=True):
            key=k+':'+s;p['pairs'][key]=[x+y for x,y in zip(p['pairs'][key],d,strict=True)]
        p['inter'][k]=[x+y for x,y in zip(p['inter'][k],(delta[-1]-delta[0]).tolist(),strict=True)]
    finish(out,'MAIN_COLUMN','MISSING_REST_COLUMN_SEALED',labels_read=False,read_other=False,
         original=sha(ORIG/'MAIN5.json'),rest_column=3,geometry_recomputed=0,device=t.cuda.get_device_name(),predictions=p)
if __name__=='__main__':run()

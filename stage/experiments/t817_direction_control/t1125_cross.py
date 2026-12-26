"""Post hoc timing contrasts on sealed interval certificates. No simulation or profile construction."""
import numpy as np
from pathlib import Path
import sys,traceback,time
import t1091_r1_exporter as x
O=x.RUNS/'t1125_shift'
from t1125_shift import save
def register(g):
    out=x.read(O/'INDEPENDENT.json')
    assert out['main_sha']==x.sha(O/'RESULT.json')
    paths=[x.DOC/'T1125_SHIFT_CROSS_NOTE.md',x.HERE/'t1125_cross.py',x.HERE/'t1125_cross_audit.py',O/'RESULT.json',O/'INDEPENDENT.json',O/'REGISTRATION.json']
    for n,h in out['step_files'].items():
        f=O/(n+'.npz')
        assert x.sha(f)==h
        paths.append(f)
    assert len(out['step_files'])==18
    save(O/'CROSS_PLAN.json',dict(pins={str(p.relative_to(x.ROOT)):x.sha(p) for p in paths},
         starts=[400,600],max_s=210,physics=0,extra_static_calls=0,analysis='post hoc, descriptive constraints only',resource=g.stats(),**x.identity(),**x.BASE))
def rate(idx,low,high,start):
    assert np.all(low<=high) and start<min(idx)
    t=np.r_[start,idx]
    a=np.r_[0.,low];b=np.r_[0.,high]
    i,j=np.triu_indices(len(t),k=1)
    dt=(t[j]-t[i])/500.
    def best(val):
        k=val.argmax()
        return dict(mps=max(0.,val[k]),from_step=t[i[k]],to_step=t[j[k]])
    inc=best((a[j]-b[i])/dt);dec=best((a[i]-b[j])/dt)
    return dict(up=inc,down=dec,peak=max(inc['mps'],dec['mps']))
def main(g):
    auth=x.read(O/'CROSS_PLAN.json')
    for p,h in auth['pins'].items():assert x.sha(x.ROOT/p)==h
    allcases=x.read(O/'RESULT.json')['cases']
    groups={}
    for label,select in [('wide',lambda v:v['group']=='rear' and v['width']=='wide'),('narrow',lambda v:v['group']=='rear' and v['width']=='narrow'),
            ('slow',lambda v:v['group']=='rear' and v['speed']==0),('fast',lambda v:v['group']=='rear' and v['speed']==1),
            ('front',lambda v:v['group']=='front')]:
        z=[v for v in allcases.values() if select(v)]
        groups[label]=dict(n=len(z),complete=sum(v['complete'] for v in z),steps=sum(v['count'] for v in z),
           by_mode={mode:dict(counts=np.sum([v[mode]['counts'] for v in z],axis=0).tolist(),
           impossible=sum(v[mode]['pointwise']=='impossible' for v in z),feasible=sum(v[mode]['pointwise']=='feasible' for v in z),
           constant_feasible=sum(v[mode]['constant']=='feasible' for v in z),
           first_impossible_steps=sorted(v[mode]['first_impossible'] for v in z if v[mode]['first_impossible'] is not None))
           for mode in ('signed','forward')})
    keys=[n for n,v in allcases.items() if v['group']=='rear' and v['width']=='wide']
    assert len(keys)==6
    b=np.empty((6,1801,4))
    b[:,:,[0,2]]=-np.inf;b[:,:,[1,3]]=np.inf
    for i,n in enumerate(keys):
        with np.load(O/(n+'.npz'),allow_pickle=False) as f:
            assert f['valid'].all()
            b[i,f['step']]=f['bounds_m']
    alive=np.isfinite(b[:,:,0]).sum(0)
    def compare(mask):
        ticks=np.flatnonzero(mask)
        result=dict(first=ticks[0],last=ticks[-1],n=len(ticks))
        for k,label in [(0,'necessary'),(2,'sufficient')]:
            g.check()
            low=np.maximum(0,b[:,ticks,k].max(0));high=b[:,ticks,k+1].min(0)
            lo=ticks[low.argmax()];hi=ticks[high.argmin()]
            result[label]=dict(constant=[low.max(),high.min()],constant_deficit_m=low.max()-high.min(),
              lower_witness=[keys[b[:,lo,k].argmax()],lo],upper_witness=[keys[b[:,hi,k+1].argmin()],hi],
              pointwise_empty=int(sum(low>high)),min_width_m=min(high-low),tightest_step=ticks[(high-low).argmin()],
              rate={str(start):rate(ticks,low,high,start) for start in auth['starts']} if (low<=high).all() else None)
        return result
    save(O/'CROSS.json',dict(plan=x.sha(O/'CROSS_PLAN.json'),groups=groups,union=compare(alive>0),overlap=compare(alive==6),
          physics=0,static=0,resource=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():
        try:
            g=x.Guard()
            if sys.argv[1]=='register':register(g)
            else:
                assert sys.argv[1]=='readout'
                save(O/'CROSS_START.json',x.identity())
                main(g)
        except BaseException:
            save(O/f'CROSS_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

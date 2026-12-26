"""Explain changes at every newly admitted root plus the other calibrated errors.
The IDs below are retrieved from the archive for reporting, never used by a model.
"""
import fcntl
import numpy as np
from t976_report import raw,out,auth,R,cal,fixed,read,write,names


def records():
    d=read(auth);p=read(raw/'review/RESULT.json');c=read(out/'CHECK.json')
    loc={j:(s,k) for s,v in enumerate(d['slots']) for k,j in enumerate(v)}
    changed=set(p['added']+p['lost'])
    for method in ('control','joint'):
        changed.update(r['key'] for r in c['unsafe_releases'][method])
        changed.update(r['key'] for r in c['extrema'][method]['calibration'])
    rows={}
    for key in sorted(changed):
        cal.guard()
        i=p['keys'].index(key);assert i>=128
        first=None;ids=None;traces=[]
        for arm in range(4):
            s,n=loc[i+arm*256];folder=raw/'measure'/f'slot{s}'/str(n)
            done=read(folder/'DONE.json')
            assert done['key']==key and done['arm']==names[arm]
            assert fixed.sha(folder/'trace.npz')==done['hashes']['trace.npz']
            with np.load(folder/'trace.npz',allow_pickle=False) as t:
                obs=t['states'][:3];rays=t['ids'][:3]
                if arm==0:first=obs;ids=rays
                else:assert np.array_equal(obs,first) and np.array_equal(rays,ids)
            traces.append((folder/'trace.npz').relative_to(fixed.ROOT).as_posix())
        take=(ids==1)
        observed=[float(v[mask].min()*6) if mask.any() else None for v,mask in zip(first[:,:48].astype(float),take)]
        values={k:np.array(p['models'][k]['predicted_segments'][i]).min(1) for k in ('control','joint')}
        shift=p['models']['joint']['shift_m'][i]
        assert np.max(abs(values['joint']-values['control']-shift))<1e-10
        rows[key]=dict(split=d['cards'][key]['split'],layout=d['cards'][key]['layout'],arm_order=names,
             actual_cm=[v*100 for v in p['truth'][i]],score_cm={k:(v*100).tolist() for k,v in values.items()},
             shift_cm=100*shift,second_person_rays=take.sum(1).tolist(),min_return_m=observed,traces=traces)
    return dict(posthoc=True,history_seconds=[0.,.2,.4],records=rows)


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(out/'CASES.json',records())


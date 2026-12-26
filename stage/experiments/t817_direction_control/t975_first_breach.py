"""Descriptive reconstruction of the first measured breach in all raw misses.
No new predictions, sensor channels, labels for training or policy decisions.
"""
import fcntl
import numpy as np
from t975_report import out,raw,auth,names,cal,fixed,read,write,R


def first_breach():
    cal.resource()
    check=read(out/'CHECK.json')
    d=read(auth);keys=sorted(d['cards'])
    labels=read(raw/'score/RESULT.json')['analysis']['labels']
    loc={j:(s,k) for s,v in enumerate(d['slots']) for k,j in enumerate(v)}
    rows=[]
    for item in check['unsafe_releases']['raw']:
        cal.guard()
        key=item['key'];arm=item['arm']
        i=keys.index(key);assert i>=64 and d['cards'][key]['split']=='test'
        s,k=loc[i+128*names.index(arm)]
        ep=raw/'measure'/f'slot{s}'/str(k)
        row=read(ep/'DONE.json')
        assert (row['key'],row['arm'])==(key,arm)
        for f in ['trace.npz','geometry.npy']:assert fixed.sha(ep/f)==row['hashes'][f]
        with np.load(ep/'trace.npz',allow_pickle=False) as z:
            ids=z['ids'][:3]
        geo=np.load(ep/'geometry.npy',allow_pickle=False)[:,20:23]
        t=next(j for j,r in enumerate(geo) if min(r)<.05)
        who=min(range(3),key=lambda j:geo[t,j])
        assert item['failure_at_s']==t*.002 and item['closest_pedestrian']==who+1
        returns=[int(sum(int(v)==who for v in ray)) for ray in ids]
        assert len(returns)==3 and (returns[-1]>0)==labels[key]['seen_at'][who]
        rows.append(dict(**item,category=labels[key]['category'],first_frame=t,
            fork_prefix_returns=returns,source=ep.relative_to(fixed.ROOT).as_posix()))
    assert len(rows)==check['metrics']['raw']['miss']
    return dict(posthoc=True,packets_s=[0.,.2,.4],unique_starts=len({r['key'] for r in rows}),records=rows)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(out/'FIRST_BREACH.json',first_breach())

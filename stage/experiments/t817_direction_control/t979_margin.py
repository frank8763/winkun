"""Secondary description of common arrivals, with no new simulation or fitting."""
import json,statistics,fcntl,os
from pathlib import Path
import numpy as np
from t979_tables import ARMS,R
REPORT=R/'t979_report'

def record(data):
    groups={}
    for other in ARMS[:-1]:
        stats={}
        for side,index in [('front',0),('rear',1)]:
            delta={};both={};event=[]
            for k,r in data['rows'].items():
                if r['layout']!=side:continue
                a,b=(r['arms'][t] for t in (other,ARMS[-1]))
                delta[k]=b['both_cm'][index]-a['both_cm'][index]
                if a['outcome']==b['outcome']=='arrival':
                    both[k]=delta[k]
                    for v in (a,b):
                        root=R.parents[2]/v['source']
                        g=np.load(root/'geometry.npy',mmap_mode='r',allow_pickle=False)
                        assert abs(float(min(g[:,20+index]))*100-v['both_cm'][index])<1.e-10
                else:event.append(k)
            def summary(x):
                return dict(n=len(x),up=sum(v>0 for v in x.values()),equal=sum(v==0 for v in x.values()),
                            down=sum(v<0 for v in x.values()),median_cm=statistics.median(x.values()),values_cm=x)
            assert len(delta)==16
            stats[side]=dict(all=summary(delta),both=summary(both),excluded=event)
        groups[other]=stats
    return groups

def table(groups):
    lines=['|E 相对各组|分层|全 16 个净空差中位数（cm）|共同到达|净空增 / 平 / 减|共同到达差中位数（cm）|',
          '|---|---|---:|---:|---:|---:|']
    for name,label in zip(ARMS[:-1],'ABCD'):
        for side,title in [('front','前紧'),('rear','后紧')]:
            x=groups[name][side];y=x['both']
            lines.append(f"|{label}|{title}|{x['all']['median_cm']:+.3f}|{y['n']}/16|{y['up']} / {y['equal']} / {y['down']}|{y['median_cm']:+.3f}|")
    return '\n'.join(lines)
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={14}
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=json.loads((REPORT/'DETAIL.json').read_text())
        g=record(d)
        with (REPORT/'MARGINS.json').open('x') as out:json.dump(g,out,indent=2,allow_nan=False)
        print(table(g))

"""Independent scalar recount for T1038."""
import json, math
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/new-chat/winkun')
# corrected below at runtime
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
R=ROOT/'stage/runs/t817_direction_control/t1038_evidence'
def main():
    x=json.loads((R/'RECOUNT_INPUT.json').read_text())
    rows=x['rows']; pred=x['predictions']
    valid=[]
    temporal=[]; separate=[];truth=[]
    for r,p in zip(rows,pred):
        ok=p['late'] is not None and all(r['arms'][j]['future'] is not None for j in (2,3))
        valid.append(ok)
        truth.append(min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']))
        if ok:
            h=p['late']['history']; f=p['late']['future']
            temporal.append(min(*h,*f[0])-min(*h,*f[1]))
            separate.append(p['late']['separate'][1]-p['late']['separate'][0])
        else:
            temporal.append(0.); separate.append(0.)
    e=(np.array(temporal)-np.array(truth))*1000
    q=(np.array(separate)-np.array(truth))*1000
    a=np.asarray(valid,bool)
    out=dict(n=len(rows),valid=int(a.sum()),missing=np.flatnonzero(~a).tolist(),
             temporal_rmse=float(np.sqrt(np.mean(e[a]**2))),
             separate_rmse=float(np.sqrt(np.mean(q[a]**2))),
             temporal_mae=float(np.mean(np.abs(e[a]))),
             separate_mae=float(np.mean(np.abs(q[a]))),
             release_equal=all(((np.asarray(p['late']['separate'])>=.05)&~np.asarray(p['late']['reject'])).tolist()==
                               ((np.asarray(p['late']['joint'])>=.05)&(float(p['late']['breach'])<.5)).tolist()
                               for p in pred if p['late'] is not None))
    print(json.dumps(out,sort_keys=True))
    (R/'RECOUNT.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__': main()

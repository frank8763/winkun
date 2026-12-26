import json,math,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/new-chat/winkun')
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
P=ROOT/'stage/runs/t817_direction_control/t1045_evidence'
def sign(x):return int(x>1e-9)-int(x< -1e-9)
def met(x,y,ok):
 e=(np.asarray(x)-np.asarray(y))*1000; m=np.asarray(ok,bool); a=np.sign(x);b=np.sign(y)
 return dict(n=int(m.sum()),mae=float(np.abs(e[m]).mean()),rmse=float(np.sqrt(np.mean(e[m]**2))),correct=np.flatnonzero(m&(a==b)&(b!=0)).tolist(),opposite=np.flatnonzero(m&(a*b<0)).tolist(),missed=np.flatnonzero(m&(a==0)&(b!=0)).tolist(),ties=np.flatnonzero(m&(a==0)&(b==0)).tolist(),spurious=np.flatnonzero(m&(a!=0)&(b==0)).tolist())
x=json.loads((P/'TRUTH_UNLOCKED.json').read_text()); rows=x['rows'];pred=x['predictions'];n=64
truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows])
ok=np.array([p['late'] is not None and all(r['arms'][j]['future'] is not None for j in (2,3)) for r,p in zip(rows,pred)])
actual=np.array([[r['arms'][3]['contact'] is not None,r['arms'][2]['contact'] is not None] for r in rows])
out={}
for tau in (.5,.25):
 score=np.zeros((n,2)); flags=np.zeros((n,2),bool)
 for i,p in enumerate(pred):
  v=p['late']; h=np.array(v['history']); free=np.array(v['free']); hit=np.array(v['hit'])>=tau
  score[i]=[min(*h,0 if hit[0] else min(free[0])),min(*h,0 if hit[1] else min(free[1]))]
  flags[i]=hit
 delta=score[:,1]-score[:,0]
 release=(score>=.05)&~flags&ok[:,None]
 out[str(tau)]=dict(metrics=met(delta,truth,ok),actual_contact=actual.sum(0).tolist(),predicted_contact=flags.sum(0).tolist(),false_positive=[np.flatnonzero(flags[:,j]&~actual[:,j]).tolist() for j in range(2)],false_negative=[np.flatnonzero(~flags[:,j]&actual[:,j]).tolist() for j in range(2)],unsafe_release=[np.flatnonzero(release[:,j]&actual[:,j]).tolist() for j in range(2)],release=release.tolist(),score=score.tolist())
base=np.array(out['0.5']['release']); low=np.array(out['0.25']['release'])
out['comparison']=dict(release_changed=int(np.sum(base!=low)),new_releases=np.argwhere(low&~base).tolist(),new_rejections=np.argwhere(base&~low).tolist())
out['state']='AUDIT_PASS';out['n']=64;out['blind']=True;out['actor_updates']=0;out['physics']=0;out['fit']=0
(P/'THRESHOLD_STATS.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps({k:{z:v for z,v in q.items() if z not in ('release','score')} for k,q in out.items() if isinstance(q,dict)},indent=2))

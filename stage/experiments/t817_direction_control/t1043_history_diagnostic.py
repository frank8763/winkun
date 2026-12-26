"""T1043 zero-physics history/future diagnostic over locked T1041 rows."""
import json,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel';R=ROOT/'stage/runs/t817_direction_control';P=R/'t1041_evidence';OUT=R/'t1043_history_diagnostic';OUT.mkdir(exist_ok=False)
x=json.loads((P/'TRUTH_UNLOCKED.json').read_text());rows=x['rows'];pred=x['predictions']
truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows])
contact=[];history=[];future=[];joint=[];separate=[]
for r,p in zip(rows,pred):
 v=p['late']; h=v['history'];f=v['future']
 contact.append(any(r['arms'][j]['contact'] is not None for j in (2,3)))
 history.append(float(h[1]-h[0]))
 future.append(min(f[1])-min(f[0]))
 joint.append(v['joint'][1]-v['joint'][0]);separate.append(v['separate'][1]-v['separate'][0])
contact=np.array(contact);history=np.array(history);future=np.array(future);joint=np.array(joint);separate=np.array(separate)
def met(z,m):
 e=(z-truth)[m]*1000
 return dict(n=int(m.sum()),mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),correct=int(np.sum(np.sign(z[m])==np.sign(truth[m]))),opposite=int(np.sum(np.sign(z[m])*np.sign(truth[m])<0)))
dom=np.array([min(v['history'])<=min(*v['future'][0],*v['future'][1]) for v in [p['late'] for p in pred]])
out=dict(state='PASS',n=64,physical=0,fit=0,actor_updates=0,
         all={k:met(z,np.ones(64,bool)) for k,z in [('history',history),('future',future),('joint',joint),('separate',separate)]},
         no_contact={k:met(z,~contact) for k,z in [('history',history),('future',future),('joint',joint),('separate',separate)]},
         contact={k:met(z,contact) for k,z in [('history',history),('future',future),('joint',joint),('separate',separate)]},
         history_dominant=int(dom.sum()),history_dominant_no_contact=int(np.sum(dom&~contact)),
         future_dominant_no_contact=int(np.sum(~dom&~contact)),
         forecast_sha=hashlib.sha256((P/'FORECAST.json').read_bytes()).hexdigest())
(OUT/'RESULT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2))

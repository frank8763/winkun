"""T1042 mechanism check. No new physics, fit, or actor update."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel';R=ROOT/'stage/runs/t817_direction_control';P=R/'t1041_evidence';OUT=R/'t1042_contact_gate'
OUT.mkdir(exist_ok=False)
x=json.loads((P/'TRUTH_UNLOCKED.json').read_text()); rows=x['rows'];pred=x['predictions']
assert len(rows)==len(pred)==64
truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows])
hyb=[];joint=[];sep=[];contact=[];hit_count=[]
for r,p in zip(rows,pred):
 v=p['late']; hit=np.array(v['hit'])>=.5; reject=np.array(v['reject'])
 y=np.array(v['separate'],float);j=np.array(v['joint'],float)
 # Contact-aware gate. If either alarm or breach is active, use the joint branch.
 h=np.where(hit| (float(v['breach'])>=.5),j,y)
 hyb.append(h[1]-h[0]);joint.append(j[1]-j[0]);sep.append(y[1]-y[0])
 contact.append(any(r['arms'][k]['contact'] is not None for k in (2,3)));hit_count.append(int(hit.sum()))
hyb=np.array(hyb);joint=np.array(joint);sep=np.array(sep);contact=np.array(contact)
assert np.array_equal(hyb,joint)
def rmse(x,m): return float(np.sqrt(np.mean(((x-truth)[m]*1000)**2)))
def mae(x,m): return float(np.mean(np.abs((x-truth)[m]*1000)))
out=dict(state='PASS',n=64,physical=0,fit=0,actor_updates=0,
         exact_equal=True,changed=0,contact_n=int(contact.sum()),no_contact_n=int((~contact).sum()),
         predicted_alarm_cases=int(sum(hit_count)),all=dict(joint_rmse=rmse(joint,np.ones(64,bool)),hybrid_rmse=rmse(hyb,np.ones(64,bool)),separate_rmse=rmse(sep,np.ones(64,bool))),
         contact=dict(joint_rmse=rmse(joint,contact),hybrid_rmse=rmse(hyb,contact),separate_rmse=rmse(sep,contact)),
         no_contact=dict(joint_rmse=rmse(joint,~contact),hybrid_rmse=rmse(hyb,~contact),separate_rmse=rmse(sep,~contact)),
         forecast_sha=hashlib.sha256((P/'FORECAST.json').read_bytes()).hexdigest())
(OUT/'RESULT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2))

import json,math
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun'); P=ROOT/'stage/runs/t817_direction_control/t1045_evidence'
x=json.loads((P/'TRUTH_UNLOCKED.json').read_text()); rows=x['rows']; pred=x['predictions']
truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows]); actual=np.array([[r['arms'][3]['contact'] is not None,r['arms'][2]['contact'] is not None] for r in rows]); out={}
for tau in (0.5,0.25):
 z=[]; flags=[]
 for p in pred:
  v=p['late'];hit=np.array(v['hit'])>=tau;h=np.array(v['history']);f=np.array(v['free']);z.append([min(*h,0 if hit[0] else min(f[0])),min(*h,0 if hit[1] else min(f[1]))]);flags.append(hit)
 z=np.asarray(z);flags=np.asarray(flags);d=z[:,1]-z[:,0];e=(d-truth)*1000
 out[str(tau)]=dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(np.abs(e))),predicted=flags.sum(0).tolist(),fp=[int(np.sum(flags[:,j]&~actual[:,j])) for j in range(2)],fn=[int(np.sum(~flags[:,j]&actual[:,j])) for j in range(2)],unsafe=[int(np.sum((z[:,j]>=.05)&~flags[:,j]&actual[:,j])) for j in range(2)])
assert out['0.25']['fn'][0] < out['0.5']['fn'][0] and out['0.25']['fp'][0] > out['0.5']['fp'][0]
(P/'THRESHOLD_RECOUNT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n'); print(json.dumps(out,indent=2))

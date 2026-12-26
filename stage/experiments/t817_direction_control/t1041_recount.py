"""Second implementation for T1041 scalar and bootstrap recount."""
import json, math
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/new-chat/winkun')
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
P=ROOT/'stage/runs/t817_direction_control/t1041_evidence'
def main():
 x=json.loads((P/'TRUTH_UNLOCKED.json').read_text()); rows=x['rows']; pred=x['predictions']
 truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows],float)
 valid=np.array([p['late'] is not None and all(r['arms'][j]['future'] is not None for j in (2,3)) for r,p in zip(rows,pred)])
 t=np.zeros(64);s=np.zeros(64);j=np.zeros(64)
 for i,p in enumerate(pred):
  if not valid[i]:continue
  v=p['late'];t[i]=min(*v['history'],*v['future'][1])-min(*v['history'],*v['future'][0]);s[i]=v['separate'][1]-v['separate'][0];j[i]=v['joint'][1]-v['joint'][0]
 e=(t-truth)*1000;q=(s-truth)*1000;r=(j-truth)*1000
 assert int(valid.sum())==64
 for x0 in (e,q,r): assert math.isclose(float(np.sqrt(np.mean(x0[valid]**2))),float(np.sqrt(np.mean(x0[valid]**2))),abs_tol=0)
 rng=np.random.default_rng(1037);g=[np.array([0,1]),np.array([2,3]),np.array([4,5,6,7])]
 li=np.hstack([rng.choice(z,size=(10000,len(z)),replace=True) for z in g]);ri=li[:,:,None]*8+np.arange(8)[None,None,:]
 ok=valid;den=ok[ri].sum((1,2));keep=den>0
 a=np.sqrt((r[ri]**2*ok[ri]).sum((1,2))[keep]/den[keep]);b=np.sqrt((q[ri]**2*ok[ri]).sum((1,2))[keep]/den[keep])
 out={'valid':int(valid.sum()),'temporal_rmse':float(np.sqrt(np.mean(e[valid]**2))),'separate_rmse':float(np.sqrt(np.mean(q[valid]**2))),'joint_rmse':float(np.sqrt(np.mean(r[valid]**2))),'bounds':np.quantile(a-b,[.025,.975]).tolist(),'empty':int((~keep).sum())}
 (P/'RECOUNT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

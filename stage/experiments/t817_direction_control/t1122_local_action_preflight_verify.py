import json,hashlib,math
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1122_local_action_preflight';SUP=R/'t1098_readout/preflight/support_contract.json';D=O/'RESULT.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 g=x.Guard();r=json.loads(D.read_text());s=json.loads(SUP.read_text());assert r['families']==[f'T1122-F{i:04d}' for i in range(4)];assert len(r['cards'])==8
 nom=np.array(r['nominal_action']);acts=np.array(r['actions']);assert acts.shape==(9,2);assert len({tuple(z) for z in acts})==9
 dist=np.linalg.norm(acts-nom,axis=1);assert np.allclose(dist,r['action_distances'],rtol=0,atol=1e-15);assert max(dist)<float(s['d_max']) and abs(float(s['d_max'])-r['d_max'])<1e-15
 for k,c in r['cards'].items():
  a=np.asarray(c['origin'][:2],float);v=np.asarray(c['velocity'][:2],float);best=1e99
  for j in range(901):g.check();best=min(best,float(np.linalg.norm((a[0]+.002*j*v[0])-(a[1]+.002*j*v[1]))*1000-650))
  assert abs(best-r['geometry_upper_mm'][k])<1e-9
 assert all(r['geometry_feasible'].values());out={'status':'PASS_INDEPENDENT_RECHECK','decision':'PHYSICAL_BLOCK_PENDING','result_sha':sha(D),'families':r['families'],'cards':len(r['cards']),'max_action_distance':max(dist),'d_max':float(s['d_max']),'geometry_upper_mm':r['geometry_upper_mm'],'geometry_feasible':r['geometry_feasible'],'parameters_updated':0,'optimizer_steps':0,'actor_updates':0,'closed_loop_benefit':'NOT_MEASURED','remote':'NOT_VERIFIED','resources':g.stats(),**x.identity()};(O/'INDEPENDENT_RECHECK.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps(out,sort_keys=True))
main()

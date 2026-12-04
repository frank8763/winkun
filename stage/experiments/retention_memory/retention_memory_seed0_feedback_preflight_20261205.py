"""Zero-physics preflight for two-stage native consequence feedback."""
from pathlib import Path
import copy,json,sys
ROOT=Path(__file__).resolve().parents[3]; DOC=ROOT/'stage/docs/day_20261204/retention_memory_seed0_feedback_20261205'; OUT=ROOT/'stage/runs/retention_memory_seed0_feedback_preflight_20261205'
sys.path.insert(0,str(ROOT/'stage/experiments/retention_memory'))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as C

def save(p,x): Path(p).parent.mkdir(parents=True,exist_ok=True); Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def rows(logic):
 out=[]
 for path,task in C.SEEDS[0]:
  r=R.rec(logic,path,task); r['consequence']=1.0 if task=='dev_task6_04' else .75; out.append(r)
 return out
def live_update(logic,records,risks):
 _,actor,value,adam,_=R.chain(logic); params=R.L.M.L.variables(actor)
 for _ in range(4):
  groups,conf=C.groups_and_conflicts(logic,actor,value,records); weights=[1.+float(r)+2.*c for r,c in zip(risks,conf,strict=True)]; adam.zero_grad(set_to_none=True); terms=[]; replay=[]
  for f,raw,old,target,adv in groups:
   ratio=(R.L.density(R.L.M.location(actor,f),raw)-old).exp(); terms.append(-R.L.torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/512); replay.append((R.L.M.location(actor,f).clamp(-1,1)-target.unsqueeze(-1)).square().mean()/.2**2)
  loss=R.L.torch.stack(terms).mean()+10.*(weights[0]*replay[0]+weights[1]*replay[1])/sum(weights); loss.backward(); R.L.torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True); adam.step()
 return actor
def main():
 logic=R.B.R.load_logic(); rec=rows(logic); _,g0,_,_,_=R.chain(logic); g,_,_,*_ = F.update(logic,'G',rec); _,co,_,_,_,_,_=C.cstar_update(logic,rec); cl=live_update(logic,rec,[1.,.75])
 hashes={'G':g.phash(),'C_offline':co.phash(),'C_live':cl.phash()}; assert len(set(hashes.values()))==3
 out={'state':'PASS_ZERO_PHYSICS_CROSS_TASK_FEEDBACK','native_physics_steps':0,'native_simulator_started':False,'policy_hashes':hashes,'probe_tasks':['t502_field_sector2_offset1'],'evaluation_tasks':['t502_field_sector2_offset1','dev_task6_21','dev_task3_16'],'heldout_used_for_training':False,'forbidden_tasks_accessed':[],'budget':{'records':12,'physics_cap':500000,'commands_cap':15,'science_seconds':900,'audit_seconds':120,'backup_seconds':240,'output_mib':12,'admission_mib':16}}
 save(DOC/'PREFLIGHT.json',out); save(OUT/'PREFLIGHT.json',out); print(json.dumps({'state':out['state'],'native_physics_steps':0,'policy_hashes':hashes}))
if __name__=='__main__': main()

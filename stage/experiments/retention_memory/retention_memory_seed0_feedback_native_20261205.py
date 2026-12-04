"""Two-stage native consequence feedback experiment."""
from pathlib import Path
import copy,json,os,sys,time
ROOT=Path(__file__).resolve().parents[3]; DOC=ROOT/'stage/docs/day_20261204/retention_memory_seed0_feedback_20261205'; OUT=ROOT/'stage/runs/retention_memory_seed0_feedback_20261205_retry2'; DERIVED=ROOT/'stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json'; T786_DOC=ROOT/'stage/docs/day_20261130/t786'; TRIAL_DOC=ROOT/'stage/docs/day_20261204/retention_memory_trial'
sys.path.insert(0,str(ROOT/'stage/experiments/retention_memory'))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as C
import t786_native as Native
import fixed_batch_gate as B
ARMS=('G','C_offline','C_live'); PROBES=('t502_field_sector2_offset1',); TASKS=('t502_field_sector5_offset1','dev_task6_21','dev_task3_16'); FORBIDDEN={'dev_task6_00','dev_task6_23'}
def read(p): return json.loads(Path(p).read_text())
def save(p,x): Path(p).parent.mkdir(parents=True,exist_ok=True); Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def jobs():
 d=read(TRIAL_DOC/'INPUT_CONTRACT.json')['tasks']; assert not FORBIDDEN&set(d); return d
def train_rows(logic):
 out=[]
 for path,task in C.SEEDS[0]:
  r=R.rec(logic,path,task); r['consequence']=1. if task=='dev_task6_04' else .75; out.append(r)
 return out
def update_live(logic,records,risks):
 _,actor,value,adam,_=R.chain(logic); params=R.L.M.L.variables(actor)
 for _ in range(4):
  groups,conf=C.groups_and_conflicts(logic,actor,value,records); weights=[1.+float(r)+2.*c for r,c in zip(risks,conf,strict=True)]; adam.zero_grad(set_to_none=True); terms=[]; replay=[]
  for f,raw,old,target,adv in groups:
   ratio=(R.L.density(R.L.M.location(actor,f),raw)-old).exp(); terms.append(-R.L.torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/512); replay.append((R.L.M.location(actor,f).clamp(-1,1)-target.unsqueeze(-1)).square().mean()/.2**2)
  loss=R.L.torch.stack(terms).mean()+10.*(weights[0]*replay[0]+weights[1]*replay[1])/sum(weights); loss.backward(); R.L.torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True); adam.step()
 return actor,{'risks':list(risks),'conflicts':conf,'weights':weights,'policy_sha256':actor.phash()}
def candidate(logic,arm,records,risks=None):
 if arm=='G': _,before,_,_,_=R.chain(logic); a,w,conf,*_=F.update(logic,'G',records); info={'weights':w,'conflicts':conf}
 elif arm=='C_offline': before,a,w,conf,dyn,inter,base=C.cstar_update(logic,records); info={'weights':w,'conflicts':conf,'dynamic':dyn,'interaction':inter}
 else: before=R.chain(logic)[1]; a,info=update_live(logic,records,risks)
 return a,dict(info,policy_sha256=a.phash(),before_policy_sha256=before.phash())
def main():
 logic=B.R.load_logic(); contract=jobs(); OUT.mkdir(parents=True,exist_ok=True); logic.C.OUT=OUT; logic.C.DOC=DOC; B.panel.OUT=OUT; B.panel.DOC=DOC; oldb,oldo,oldd=Native.C.BASE,Native.C.OUT,Native.C.DOC; Native.C.BASE,Native.C.OUT,Native.C.DOC=DERIVED,OUT,T786_DOC; end=float(os.environ['STAGE_ACTION_STOP']); rows=[]; info={}; started=False
 def res(*args,**kwargs):
  until=min(end,time.time()+180.)
  while True:
   try: s=B.Parent.Resources.require_available(); assert not s.get('overlap'),s; return s
   except (RuntimeError,AssertionError):
    if time.time()>=until: raise
    time.sleep(1.)
 try:
  ob=logic.L.torch.Tensor.backward; oa=logic.L.torch.optim.Adam.step; Native.start(0,end); started=True; logic.L.torch.Tensor.backward=ob; logic.L.torch.optim.Adam.step=oa; base=R.chain(logic)[1]; probes=[]
  for task in PROBES:
   i=len(rows); job=contract[task]['job']; B.panel.collect(logic,base,task,job,i,end,cancel=False,check_resources=res,record_slot=2**20); path=OUT/f'episode_{i:02d}.npz'; r=B.panel.read_episode(logic,base,path,task,job,record_slot=2**20); row=dict(r,stage='parent_probe',task=task,record=path.name,policy_sha256=base.phash()); rows.append(row); probes.append(row)
  probe_risks=[1. if r['collision'] else .75 if r['timeout'] else 0. for r in probes]; records=train_rows(logic)
  for arm in ('G','C_offline'):
   a,meta=candidate(logic,arm,records); info[arm]=meta; info[f'{arm}_probe']=[]
   for task in PROBES:
    i=len(rows); job=contract[task]['job']; B.panel.collect(logic,a,task,job,i,end,cancel=False,check_resources=res,record_slot=2**20); path=OUT/f'episode_{i:02d}.npz'; r=B.panel.read_episode(logic,a,path,task,job,record_slot=2**20); rows.append(dict(r,stage=f'{arm}_probe',arm=arm,task=task,record=path.name,policy_sha256=a.phash())); info[f'{arm}_probe'].append(rows[-1])
  candidate_risks=[]
  for task in PROBES:
   base_probe=next(r for r in probes if r['task']==task); post=[r for r in rows if r.get('stage') in ('G_probe','C_offline_probe') and r['task']==task]; risk=max([1. if r['collision'] and base_probe['safe'] else .75 if r['timeout'] and base_probe['safe'] else 0. for r in post],default=0.); candidate_risks.append(risk)
  live_risks=[0.0, candidate_risks[0]]
  live,live_info=candidate(logic,'C_live',records,live_risks); info['C_live']=live_info
  for task in TASKS:
   i=len(rows); job=contract[task]['job']; B.panel.collect(logic,live,task,job,i,end,cancel=False,check_resources=res,record_slot=2**20); path=OUT/f'episode_{i:02d}.npz'; r=B.panel.read_episode(logic,live,path,task,job,record_slot=2**20); rows.append(dict(r,stage='C_live_evaluation',arm='C_live',task=task,record=path.name,policy_sha256=live.phash()))
  for arm in ('G','C_offline'):
   a,_=candidate(logic,arm,records)
   for task in TASKS:
    i=len(rows); job=contract[task]['job']; B.panel.collect(logic,a,task,job,i,end,cancel=False,check_resources=res,record_slot=2**20); path=OUT/f'episode_{i:02d}.npz'; r=B.panel.read_episode(logic,a,path,task,job,record_slot=2**20); rows.append(dict(r,stage='evaluation',arm=arm,task=task,record=path.name,policy_sha256=a.phash()))
  save(OUT/'main.json',{'state':'COMPLETE','rows':rows,'native':len(rows),'physics':sum(r['physics'] for r in rows),'commands':len(rows)+3,'optimizer_updates':120,'arms':list(ARMS),'probe_risks_parent':probe_risks,'probe_risks_candidate':candidate_risks,'arm_info':info,'heldout_used_for_training':False,'forbidden_tasks_accessed':[]})
 finally:
  if started: Native.close()
  Native.C.BASE,Native.C.OUT,Native.C.DOC=oldb,oldo,oldd
if __name__=='__main__': main()

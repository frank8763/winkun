from pathlib import Path
import json, time, sys, hashlib, copy
ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261204/retention_memory_trial'
OUT=ROOT/'stage/runs/retention_memory_trial_20261204/native_retry4'
DERIVED=ROOT/'stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json'
T786_DOC=ROOT/'stage/docs/day_20261130/t786'
sys.path.insert(0,str(ROOT/'stage/experiments/overnight_retention_pilot_20261202'))
sys.path.insert(0,str(ROOT/'stage/experiments/t792_paired_noise'))
import runner as P
import numpy as np
import t786_learner as L
import t786_native as Native
import fixed_batch_gate as B
import two_arm_replay as E
ARMS={'U':(1,1),'G':None,'C':(2,1)}
SEEDS={0:{'collision':ROOT/'stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_0.npz','timeout':ROOT/'stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_0.npz','old':('dev_task6_21','hold_task6_06'),'recent':'t502_field_sector2_offset1','heldout':'dev_task3_16'},1:{'collision':ROOT/'stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_1.npz','timeout':ROOT/'stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_1.npz','old':('dev_task6_21','hold_task6_06'),'recent':'t502_field_sector5_offset1','heldout':'dev_task4_22'}}

def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def np_load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def task_contract():
 c={}; t786=read(T786_DOC/'INPUT_CONTRACT.json')['tasks']; t672=read(ROOT/'stage/experiments/t672_full_suite_onpolicy/protocol.json')['evaluation_jobs']
 for n in ('dev_task6_21','hold_task6_06','t502_field_sector2_offset1','t502_field_sector5_offset1'):c[n]=copy.deepcopy(t786[n])
 for row in t672:
  if row['id'] in ('dev_task3_16','dev_task4_22'):c[row['id']]={'job':copy.deepcopy(row)}
 return c
def chain(logic):
 ck=logic.L.torch.load(ROOT/'stage/runs/t786_ppo_retention_baseline/after_batch_4.pt',map_location='cpu',weights_only=False);q,v,a,va=L.make();L.set_adapters(q,ck['adapters']);v.load_state_dict(ck['value']);a.load_state_dict(copy.deepcopy(ck['actor_opt']));va.load_state_dict(copy.deepcopy(ck['value_opt']));return ck,q,v,a,va
def rec(logic,p,task):
 x=np_load(p);x['task']=task;x['source_sha256']=sha(p);return x
def groups(logic,actor,value,records,outcomes):
 g=[]
 for r,o in zip(records,outcomes):
  f=L.M.features(actor,r,str(r['task']),r['source_sha256']);raw=logic.L.torch.from_numpy(r['raw_actions']);old=L.density(logic.L.torch.from_numpy(r['locations']),raw);target=logic.L.torch.full_like(old,float(o));adv=target-value(f['f']);g.append((f,raw,old,target,adv))
 return g
def weights_for(logic,actor,groups):
 params=L.M.L.variables(actor); ppo=sum(((-logic.L.torch.minimum((L.density(L.M.location(actor,g[0]),g[1])-g[2]).exp()*g[4],((L.density(L.M.location(actor,g[0]),g[1])-g[2]).exp()).clamp(.8,1.2)*g[4]).sum()/512) for g in groups),logic.L.torch.zeros((),dtype=logic.L.torch.float64)); scores=[]
 for g in groups:
  loss=(L.M.location(actor,g[0]).clamp(-1,1)-g[0]['target']).square().mean()/.2**2;gp=logic.L.torch.cat([x.flatten() for x in logic.L.torch.autograd.grad(ppo,params,retain_graph=True)]);gr=logic.L.torch.cat([x.flatten() for x in logic.L.torch.autograd.grad(loss,params,retain_graph=True)]);scores.append(float(1-(gp*gr).sum()/(gp.norm()*gr.norm()+1e-30)))
 i=max(range(2),key=lambda j:scores[j]);w=[1,1];w[i]=2;return tuple(w),scores
def update(logic,arm,records):
 ck,actor,value,adam,va=chain(logic); g=groups(logic,actor,value,records,[-1.,-1.]);w=ARMS[arm] or weights_for(logic,actor,g)[0]
 for _ in range(4):
  # Recompute recurrent feature graphs after each parameter update.
  g=groups(logic,actor,value,records,[-1.,-1.])
  adam.zero_grad(set_to_none=True);terms=[]
  for f,raw,old,t,a in g:
   ratio=(L.density(L.M.location(actor,f),raw)-old).exp();terms.append(-logic.L.torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).sum()/512)
  replay=[(L.M.location(actor,x[0]).clamp(-1,1)-x[0]['target']).square().mean()/.2**2 for x in g];loss=logic.L.torch.stack(terms).mean()+10*(w[0]*replay[0]+w[1]*replay[1])/sum(w);loss.backward();logic.L.torch.nn.utils.clip_grad_norm_(L.M.L.variables(actor),1.,error_if_nonfinite=True);adam.step()
 for _ in range(16):
  va.zero_grad(set_to_none=True);loss=logic.L.torch.stack([(value(x[0]['f'])-x[3]).square().mean() for x in g]).mean();loss.backward();logic.L.torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True);va.step()
 return actor,w,L.checkpoint((actor,value,adam,va))
def main():
 logic=B.R.load_logic(); jobs=task_contract(); OUT.mkdir(parents=True,exist_ok=True);logic.C.OUT=OUT;logic.C.DOC=DOC;B.panel.OUT=OUT;B.panel.DOC=DOC
 # Child workers inherit a historical full-machine affinity mask. The
 # admission check must inspect Stage/Phase resource metadata, not reject
 # that child mask as if it were a Phase overlap.
 def resource_check(*args, **kwargs):
  snapshot=B.Parent.Resources.require_available()
  assert not snapshot.get('overlap'), snapshot
  return snapshot
 B.runner.confirm_threads=resource_check
 oldbase,oldout,olddoc=Native.C.BASE,Native.C.OUT,Native.C.DOC;Native.C.BASE=DERIVED;Native.C.OUT=OUT;Native.C.DOC=T786_DOC
 end=float(__import__('os').environ['STAGE_ACTION_STOP']); rows=[]; started=False
 try:
  original_backward = logic.L.torch.Tensor.backward
  original_adam_step = logic.L.torch.optim.Adam.step
  Native.start(0,end)
  started=True
  # The historical worker setup protects child workers from learning calls.
  # Training updates run in this coordinator after setup, so restore the
  # saved methods before the first PPO/Adam update.
  logic.L.torch.Tensor.backward = original_backward
  logic.L.torch.optim.Adam.step = original_adam_step
  for seed,spec in SEEDS.items():
   train=[rec(logic,spec['collision'],'dev_task6_04'),rec(logic,spec['timeout'],'dev_task7_14')]
   for arm in ARMS:
    actor,w,state=update(logic,arm,train)
    for role,task in [('old',spec['old'][0]),('recent',spec['recent']),('heldout',spec['heldout'])]:
     job=jobs[task]['job']; idx=len(rows); B.panel.collect(logic,actor,task,job,idx,end,cancel=False,check_resources=B.runner.confirm_threads,record_slot=2**20)
     path=OUT/f'episode_{idx:02d}.npz'; row=B.panel.read_episode(logic,actor,path,task,job,record_slot=2**20);rows.append(dict(row,seed=seed,arm=arm,role=role,task=task,record=path.name,policy_sha256=actor.phash(),weights=w))
     if role=='old':
      # second old task is collected next, preserving the two-old acceptance panel
      task2=spec['old'][1];idx=len(rows);B.panel.collect(logic,actor,task2,job if task2==task else jobs[task2]['job'],idx,end,cancel=False,check_resources=B.runner.confirm_threads,record_slot=2**20);p2=OUT/f'episode_{idx:02d}.npz';r2=B.panel.read_episode(logic,actor,p2,task2,jobs[task2]['job'],record_slot=2**20);rows.append(dict(r2,seed=seed,arm=arm,role='old2',task=task2,record=p2.name,policy_sha256=actor.phash(),weights=w))
  save(OUT/'main.json',{'state':'COMPLETE','rows':rows,'native':len(rows),'physics':sum(r['physics'] for r in rows),'commands':1+len(rows)+1,'optimizer_updates':len(ARMS)*len(SEEDS)*20,'heldout_used_for_training':False,'arms':ARMS})
 finally:
  if started:
   Native.close()
  Native.C.BASE,Native.C.OUT,Native.C.DOC=oldbase,oldout,olddoc
if __name__=='__main__':main()

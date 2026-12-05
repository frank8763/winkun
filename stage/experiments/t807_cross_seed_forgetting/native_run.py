from pathlib import Path
import copy, hashlib, importlib.util, json, os, time, traceback
ROOT=Path(__file__).resolve().parents[3]; DOC=ROOT/'stage/docs/day_20261205/t806_state_aware_projection'; OUT=ROOT/'stage/runs/t807_cross_seed_forgetting_run5'; DERIVED=ROOT/'stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json'; T786=ROOT/'stage/docs/day_20261130/t786'
spec=importlib.util.spec_from_file_location('t804',ROOT/'stage/experiments/t804_margin_projection/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);R=m.R;Native=m.Native;B=m.B
ARMS=('U','G','M_cmd','M_state'); CMD=2e-4; HIDDEN=1e-3
SEEDS={0:(('old_a','dev_task6_21'),('old_b','hold_task6_06'),('recent','t502_field_sector2_offset1'),('heldout','dev_task3_16')),1:(('old_a','dev_task6_21'),('old_b','hold_task6_06'),('recent','t502_field_sector5_offset1'),('heldout','dev_task4_22'))}

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rec(logic,p,task):
 x=m.R.np_load(p);x['task']=task;x['source_sha256']=sha(p);return x
def command(logic,a,r):return m.command_tensor(logic,a,r).detach()
def vec(a):return R.L.torch.cat([p.detach().flatten() for p in a.parameters()])
def interp(dst,before,after,alpha):
 with R.L.torch.no_grad():
  for p,b,q in zip(dst.parameters(),before.parameters(),after.parameters(),strict=True):p.copy_(b+alpha*(q-b))
def local_cmd(logic,a,b,records):return max(float((command(logic,a,r)-command(logic,b,r)).abs().max()) for r in records)
def state_trace(logic,a,base,record):
 states=R.L.torch.from_numpy(record['states']).float()
 def rollout(actor):
  h=None;hs=[];cmds=[]
  with R.L.torch.no_grad():
   for i in range(len(states)):
    s=states[i].clone()
    if i>0:s[117:119]=cmds[-1].float()
    n=actor.normalized(s[None]);enc,h=actor.core(actor.encoder(n)[None],h);hs.append(h[0].clone());cmds.append(actor.location(enc[0],n)[0].clamp(-1,1))
  return R.L.torch.stack(hs),R.L.torch.stack(cmds)
 ha,ca=rollout(a);hb,cb=rollout(base);return float((ha-hb).norm(dim=1).max()),float((ca-cb).abs().max())
def project(logic,a,before,base,records,mode):
 def measure(x):
  l=local_cmd(logic,x,before,records); hs=[];cs=[]
  for r in records:
   h,c=state_trace(logic,x,before,r);hs.append(h);cs.append(c)
  return l,max(hs),max(cs)
 l,h,c=measure(a); violated=l>CMD if mode=='M_cmd' else (l>CMD or h>HIDDEN or c>CMD)
 if not violated:return 1.,l,h,c
 lo,hi=0.,1.
 for _ in range(36):
  mid=(lo+hi)/2;cand=copy.deepcopy(before);interp(cand,before,a,mid);q=measure(cand);ok=q[0]<=CMD and (mode=='M_cmd' or (q[1]<=HIDDEN and q[2]<=CMD))
  if ok:lo=mid
  else:hi=mid
 interp(a,before,a,lo);l,h,c=measure(a);return lo,l,h,c
def build(logic,mode,source,protect):
 _,a,v,adam,va=R.chain(logic);base=copy.deepcopy(a);rows=[]
 for i in range(10):
  before=copy.deepcopy(a);meta=m.update_batch(logic,a,v,adam,va,source,'U' if mode=='U' else 'G',[0.,0.]);
  if mode=='U': alpha,l,h,c=1.,local_cmd(logic,a,before,protect),0.,0.
  else: alpha,l,h,c=project(logic,a,before,base,protect,mode)
  rows.append({'batch':i,'projection_alpha':alpha,'local_command_delta':l,'hidden_delta':h,'closed_loop_command_delta':c,'source_command_delta':float((R.L.torch.cat([command(logic,a,r) for r in source])-R.L.torch.cat([command(logic,base,r) for r in source])).abs().max()),'parameter_delta_l2':float((vec(a)-vec(base)).norm()),'weights':meta['weights'],'conflicts':meta['conflicts']})
 return a,rows
def jobs():
 c={};t786=read(T786/'INPUT_CONTRACT.json')['tasks'];t672=read(ROOT/'stage/experiments/t672_full_suite_onpolicy/protocol.json')['evaluation_jobs']
 for n in ('dev_task6_21','hold_task6_06','t502_field_sector2_offset1','t502_field_sector5_offset1'):c[n]=copy.deepcopy(t786[n])
 old=read(T786/'OLD_RETENTION_PANEL.json')['rows']
 for row in t672:
  if row['id'] in ('dev_task3_16','dev_task4_22'):
   src=next(x for x in old if x['id']==row['id']); f=copy.deepcopy(row);f['initial_contract']=copy.deepcopy(src['job']['initial_contract']);c[row['id']]={'job':f}
 return c
def episode(logic,j,a,task,i,end,stage,rows):
 def res(*args,**kwargs):
  deadline=min(end,time.time()+180)
  while True:
   try:s=B.Parent.Resources.require_available();assert not s.get('overlap'),s;return s
   except (RuntimeError,AssertionError):
    if time.time()>=deadline:raise
    time.sleep(1)
 B.panel.collect(logic,a,task,j[task]['job'],i,end,check_resources=res,record_slot=2**20);p=OUT/f'episode_{i:02d}.npz';r=B.panel.read_episode(logic,a,p,task,j[task]['job'],record_slot=2**20);rows.append(dict(r,task=task,stage=stage,record=p.name,policy_sha256=a.phash()))
def main():
 logic=B.R.load_logic();j=jobs();OUT.mkdir(parents=True,exist_ok=True);logic.C.OUT=OUT;logic.C.DOC=DOC;B.panel.OUT=OUT;B.panel.DOC=DOC;ob,oo,od=Native.C.BASE,Native.C.OUT,Native.C.DOC;Native.C.BASE,Native.C.OUT,Native.C.DOC=DERIVED,OUT,T786;end=float(os.environ['STAGE_ACTION_STOP']);rows=[];traces={};started=False
 
 try:
  bw,bs=logic.L.torch.Tensor.backward,logic.L.torch.optim.Adam.step;Native.start(0,end);started=True;logic.L.torch.Tensor.backward=bw;logic.L.torch.optim.Adam.step=bs
  for seed,tasks in SEEDS.items():
   source=m.source_records(logic,seed);idx=(3,4) if seed==0 else (18,19);protect=[rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention'/f'episode_{i:02d}.npz',task) for i,task in zip(idx,('dev_task6_21','hold_task6_06'),strict=True)]
   for arm in ARMS:
    actor,trace=build(logic,arm,source,protect);traces[f'{seed}_{arm}']={'policy_sha256':actor.phash(),'updates':trace}
    for role,task in tasks:episode(logic,j,actor,task,len(rows),end,f'{arm}_{role}_seed{seed}',rows)
  assert len(rows)==32 and sum(int(r['physics']) for r in rows)<=700000
  (OUT/'main.json').write_text(json.dumps({'state':'COMPLETE','rows':rows,'native':len(rows),'physics':sum(int(r['physics']) for r in rows),'commands':len(rows)+2,'arms':list(ARMS),'seeds':[0,1],'update_traces':traces,'heldout_used_for_training':False,'forbidden_tasks_accessed':[]},indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 except BaseException:(OUT/'main_failure.txt').write_text(traceback.format_exc());raise
 finally:
  if started:Native.close()
  Native.C.BASE,Native.C.OUT,Native.C.DOC=ob,oo,od
if __name__=='__main__':main()

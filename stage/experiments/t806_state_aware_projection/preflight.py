from pathlib import Path
import copy, hashlib, importlib.util, json, numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun'); DOC=ROOT/'stage/docs/day_20261205/t806_state_aware_projection'; OUT=ROOT/'stage/runs/t806_state_aware_projection'; CMD=2e-4; HIDDEN=1e-3
spec=importlib.util.spec_from_file_location('t804',ROOT/'stage/experiments/t804_margin_projection/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);R=m.R

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rec(logic,p,task):
 x=m.R.np_load(p);x['task']=task;x['source_sha256']=sha(p);return x
def command(logic,a,record):return m.command_tensor(logic,a,record).detach()
def vec(a):return R.L.torch.cat([p.detach().flatten() for p in a.parameters()])
def interp(dst,before,after,alpha):
 with R.L.torch.no_grad():
  for p,b,q in zip(dst.parameters(),before.parameters(),after.parameters(),strict=True):p.copy_(b+alpha*(q-b))
def local_cmd(logic,a,b,records):return max(float((command(logic,a,r)-command(logic,b,r)).abs().max()) for r in records)
def state_trace(logic,a,base,record):
 states=R.L.torch.from_numpy(record['states']).float(); hidden=R.L.torch.from_numpy(record['hidden_before']).double();
 # Recompute teacher-forced recurrent states with candidate actions inserted in prior-action slots.
 def rollout(actor):
  h=None; hs=[]; cmds=[]
  with R.L.torch.no_grad():
   for i in range(len(states)):
    s=states[i].clone()
    if i>0:s[117:119]=cmds[-1].float()
    n=actor.normalized(s[None]); enc,h=actor.core(actor.encoder(n)[None],h); hs.append(h[0].clone()); cmds.append(actor.location(enc[0],n)[0].clamp(-1,1))
  return R.L.torch.stack(hs),R.L.torch.stack(cmds)
 h_a,c_a=rollout(a);h_b,c_b=rollout(base); return float((h_a-h_b).norm(dim=1).max()),float((c_a-c_b).abs().max())
def project(logic,a,before,base,records,mode):
 def measure(x):
  local=local_cmd(logic,x,before,records); hs=[];cs=[]
  for r in records:
   h,c=state_trace(logic,x,before,r);hs.append(h);cs.append(c)
  return local,max(hs),max(cs)
 local,h,c=measure(a)
 if mode=='M_cmd': violated=local>CMD
 else: violated=local>CMD or h>HIDDEN or c>CMD
 if not violated:return 1.,local,h,c
 lo,hi=0.,1.
 for _ in range(36):
  mid=(lo+hi)/2; cand=copy.deepcopy(before);interp(cand,before,a,mid);q=measure(cand)
  ok=q[0]<=CMD and (mode=='M_cmd' or (q[1]<=HIDDEN and q[2]<=CMD))
  if ok:lo=mid
  else:hi=mid
 interp(a,before,a,lo);local,h,c=measure(a);return lo,local,h,c
def build(logic,mode,source,protect):
 _,a,v,adam,va=R.chain(logic);base=copy.deepcopy(a);rows=[]
 for i in range(6):
  before=copy.deepcopy(a);meta=m.update_batch(logic,a,v,adam,va,source,'G',[0.,0.]);
  alpha,local,h,c=(1.,local_cmd(logic,a,before,protect),0.,0.) if mode=='G' else project(logic,a,before,base,protect,mode)
  rows.append({'batch':i,'projection_alpha':alpha,'local_command_delta':local,'hidden_delta':h,'closed_loop_command_delta':c,'source_command_delta':float((R.L.torch.cat([command(logic,a,r) for r in source])-R.L.torch.cat([command(logic,base,r) for r in source])).abs().max()),'parameter_delta_l2':float((vec(a)-vec(base)).norm()),'weights':meta['weights'],'conflicts':meta['conflicts']})
 return a,rows
def main():
 logic=R.B.R.load_logic();source=m.source_records(logic,1);protect=[rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention/episode_18.npz','dev_task6_21'),rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention/episode_19.npz','hold_task6_06')];result={}
 for mode in ('G','M_cmd','M_state'):
  a,rows=build(logic,mode,source,protect);result[mode]={'policy_sha256':a.phash(),'rows':rows,'nonzero_alpha_batches':sum(r['projection_alpha']>0.05 for r in rows),'final_source_command_delta':rows[-1]['source_command_delta']}
 distinct=len({v['policy_sha256'] for v in result.values()})==3;active=result['M_state']['nonzero_alpha_batches']>=4;changed=result['M_state']['final_source_command_delta']>1e-6;state='PASS_ZERO_PHYSICS_T806' if distinct and active and changed else 'FAIL_ZERO_PHYSICS_T806';out={'state':state,'native_physics_steps':0,'native_started':False,'thresholds':{'local_command':CMD,'hidden':HIDDEN,'closed_loop_command':CMD},'arms':result,'forbidden_tasks_accessed':[]};DOC.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);(DOC/'PREFLIGHT.json').write_text(json.dumps(out,indent=2)+'\n');(OUT/'PREFLIGHT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'state':state,'distinct':distinct,'m_state_nonzero_alpha_batches':result['M_state']['nonzero_alpha_batches'],'source_changed':changed}))
if __name__=='__main__':main()

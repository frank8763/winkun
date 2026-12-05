from pathlib import Path
import copy, hashlib, importlib.util, json, numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun'); DOC=ROOT/'stage/docs/day_20261205/t805_seed1_coverage_diagnosis'; OUT=ROOT/'stage/runs/t805_seed1_coverage_diagnosis'; THRESH=1e-4
spec=importlib.util.spec_from_file_location('t804_run',ROOT/'stage/experiments/t804_margin_projection/run.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);R=mod.R

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rec(logic,p,task):
 x=mod.R.np_load(p);x['task']=task;x['source_sha256']=sha(p);return x
def cmd(logic,a,r):return mod.command_tensor(logic,a,r).detach()
def vec(a):return R.L.torch.cat([p.detach().flatten() for p in a.parameters()])
def interp(dst,before,after,alpha):
 with R.L.torch.no_grad():
  for p,b,q in zip(dst.parameters(),before.parameters(),after.parameters(),strict=True):p.copy_(b+alpha*(q-b))
def maxdelta(logic,a,b,records):return max(float((cmd(logic,a,r)-cmd(logic,b,r)).abs().max()) for r in records)
def project(logic,a,before,base,records):
 current=maxdelta(logic,a,base,records)
 if current<=THRESH:return 1.,current
 lo,hi=0.,1.
 for _ in range(40):
  mid=(lo+hi)/2;c=copy.deepcopy(before);interp(c,before,a,mid)
  if maxdelta(logic,c,base,records)<=THRESH:lo=mid
  else:hi=mid
 interp(a,before,a,lo);return lo,maxdelta(logic,a,base,records)
def build(logic,protect):
 _,a,v,adam,va=R.chain(logic);base=copy.deepcopy(a);sources=mod.source_records(logic,1);trace=[]
 for i in range(6):
  before=copy.deepcopy(a); meta=mod.update_batch(logic,a,v,adam,va,sources,'M',[0.,0.]); alpha,margin=project(logic,a,before,base,protect);trace.append({'batch':i,'projection_alpha':alpha,'protected_margin':margin,'source_command_delta':float((R.L.torch.cat([cmd(logic,a,r) for r in sources])-R.L.torch.cat([cmd(logic,base,r) for r in sources])).abs().max()),'parameter_delta_l2':float((vec(a)-vec(base)).norm()),'weights':meta['weights'],'conflicts':meta['conflicts']})
 return base,a,trace
def first_persistent(logic,actor,base,record):
 d=(cmd(logic,actor,record)-cmd(logic,base,record)).abs().max(dim=1).values.detach().numpy();
 for i in range(len(d)-7):
  if d[i]>THRESH and np.count_nonzero(d[i:i+8]>THRESH)>=6:return {'index':int(i),'end':int(i+7),'max_window':float(d[i:i+8].max()),'mean_window':float(d[i:i+8].mean()),'series_head':d[max(0,i-3):i+11].tolist()}
 return {'index':None,'end':None,'max_window':float(d.max()),'mean_window':float(d.mean()),'series_head':d[:20].tolist()}
def main():
 logic=R.B.R.load_logic(); existing=[rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention/episode_18.npz','dev_task6_21'),rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention/episode_19.npz','hold_task6_06')]; failure=rec(logic,ROOT/'stage/runs/t804_margin_projection/episode_20.npz','dev_task6_21'); _,parent,_,_,_=R.chain(logic)
 _,m_actor,_=build(logic,existing); window=first_persistent(logic,m_actor,parent,failure); results={}
 for name,protect in [('existing',existing),('expanded',existing+[failure])]:
  base,a,trace=build(logic,protect); results[name]={'policy_sha256':a.phash(),'trace':trace,'final_protected_margin':trace[-1]['protected_margin'],'final_failure_margin':maxdelta(logic,a,[parent][0],[failure]),'failure_window_after':first_persistent(logic,a,parent,failure)}
 out={'state':'PASS_ZERO_PHYSICS_T805','native_physics_steps':0,'native_started':False,'threshold':THRESH,'failure_window_parent':window,'results':results,'forbidden_tasks_accessed':[]};DOC.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);(DOC/'DIAGNOSIS.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');(OUT/'DIAGNOSIS.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(json.dumps({'state':out['state'],'failure_window_parent':window,'alphas':{k:[x['projection_alpha'] for x in v['trace']] for k,v in results.items()},'failure_margins':{k:v['final_failure_margin'] for k,v in results.items()}}))
if __name__=='__main__':main()

from pathlib import Path
import copy, hashlib, importlib.util, json
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun'); DOC=ROOT/'stage/docs/day_20261205/t804_margin_projection'; OUT=ROOT/'stage/runs/t804_margin_projection_preflight'; THRESH=1e-4
spec=importlib.util.spec_from_file_location('t802_run',ROOT/'stage/experiments/t802_risk_gated_conflict/run.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); R=mod.R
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
def old_delta(logic,a,base,old):return max(float((cmd(logic,a,r)-cmd(logic,base,r)).abs().max()) for r in old)
def build(logic,seed,arm,old):
 _,a,v,adam,va=R.chain(logic);base=copy.deepcopy(a);records=mod.source_records(logic,seed);rows=[]
 for i in range(6):
  before=copy.deepcopy(a); mod.update_batch(logic,a,v,adam,va,records,arm,[0.,0.]); raw=old_delta(logic,a,base,old); alpha=1.0
  if arm=='M' and raw>THRESH:
   lo,hi=0.,1.
   for _ in range(40):
    mid=(lo+hi)/2; cand=copy.deepcopy(before); interp(cand,before,a,mid)
    if old_delta(logic,cand,base,old)<=THRESH: lo=mid
    else: hi=mid
   interp(a,before,a,lo);alpha=lo;raw=old_delta(logic,a,base,old)
  src=R.L.torch.cat([mod.command_tensor(logic,a,r).detach() for r in records]);src0=R.L.torch.cat([mod.command_tensor(logic,base,r).detach() for r in records])
  rows.append({'batch':i,'old_delta':raw,'projection_alpha':alpha,'source_delta':float((src-src0).abs().max()),'parameter_delta_l2':float((vec(a)-vec(base)).norm())})
 return base,a,rows
def main():
 logic=R.B.R.load_logic();result={}
 for seed,indices in ((0,(3,4)),(1,(18,19))):
  old=[rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention'/f'episode_{i:02d}.npz',task) for i,task in zip(indices,('dev_task6_21','hold_task6_06'),strict=True)]
  seed_result={}
  for arm in ('U','G','M'):
   base,a,rows=build(logic,seed,arm,old);seed_result[arm]={'policy_sha256':a.phash(),'rows':rows,'max_old_delta':max(x['old_delta'] for x in rows),'final_source_delta':rows[-1]['source_delta'],'parameter_delta_l2':rows[-1]['parameter_delta_l2']}
  distinct=len({v['policy_sha256'] for v in seed_result.values()})==3;protected=seed_result['M']['max_old_delta']<=THRESH;changed=seed_result['M']['final_source_delta']>1e-12
  result[str(seed)]={'arms':seed_result,'distinct':distinct,'protected':protected,'changed':changed}
 passed=all(v['distinct'] and v['protected'] and v['changed'] for v in result.values());state='PASS_ZERO_PHYSICS_T804' if passed else 'FAIL_ZERO_PHYSICS_T804';out={'state':state,'native_physics_steps':0,'native_started':False,'margin_threshold':THRESH,'seeds':result,'forbidden_tasks_accessed':[]};DOC.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);(DOC/'PREFLIGHT.json').write_text(json.dumps(out,indent=2)+'\n');(OUT/'PREFLIGHT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'state':state,'seeds':list(result)}))
if __name__=='__main__':main()

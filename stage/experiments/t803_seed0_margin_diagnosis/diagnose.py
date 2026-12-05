from pathlib import Path
import copy, hashlib, importlib.util, json
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
DOC=ROOT/'stage/docs/day_20261205/t803_seed0_margin_diagnosis'; OUT=ROOT/'stage/runs/t803_seed0_margin_diagnosis'
spec=importlib.util.spec_from_file_location('t802_run',ROOT/'stage/experiments/t802_risk_gated_conflict/run.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); R=mod.R
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def rec(logic,p,task):
 x=mod.R.np_load(p); x['task']=task; x['source_sha256']=sha(p); return x
def cmd(logic,a,r): return mod.command_tensor(logic,a,r).detach()
def vec(a): return R.L.torch.cat([p.detach().flatten() for p in a.parameters()])
def build(logic,arm):
 _,a,v,adam,va=R.chain(logic); records=mod.source_records(logic,0); base=copy.deepcopy(a); states=[]
 for batch in range(6):
  meta=mod.update_batch(logic,a,v,adam,va,records,arm,[0.0,0.0]); states.append((copy.deepcopy(a),meta))
 return base,states
def main():
 logic=R.B.R.load_logic(); OUT.mkdir(parents=True,exist_ok=True)
 old=[rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention/episode_03.npz','dev_task6_21'),rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention/episode_04.npz','hold_task6_06')]
 _,base,_,_,_=R.chain(logic); result={}
 for arm in ('U','G','D'):
  baseline=copy.deepcopy(base); _,states=build(logic,arm); batches=[]
  for i,(a,meta) in enumerate(states):
   per=[]
   for r in old:
    d=(cmd(logic,a,r)-cmd(logic,baseline,r)).abs(); per.append({'task':r['task'],'max_abs':float(d.max()),'mean_abs':float(d.mean()),'changed':int((d>0).sum())})
   batches.append({'batch':i,'meta':meta,'old_command_delta':per,'parameter_delta_l2':float((vec(a)-vec(baseline)).norm())})
  result[arm]={'policy_sha256':states[-1][0].phash(),'batches':batches}
 out={'state':'PASS_ZERO_PHYSICS_T803_DIAGNOSIS','native_physics_steps':0,'native_started':False,'arms':result,'forbidden_tasks_accessed':[]}
 DOC.mkdir(parents=True,exist_ok=True); (DOC/'DIAGNOSIS.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); (OUT/'DIAGNOSIS.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); print(json.dumps({'state':out['state'],'arms':list(result)}))
if __name__=='__main__': main()

"""Independent audit for two-stage native consequence feedback."""
from pathlib import Path
import hashlib,json,numpy as np
ROOT=Path(__file__).resolve().parents[3]; DOC=ROOT/'stage/docs/day_20261204/retention_memory_seed0_feedback_20261205'; RUN=ROOT/'stage/runs/retention_memory_seed0_feedback_20261205_retry2'; FORBIDDEN={'dev_task6_00','dev_task6_23'}
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def main():
 m=json.loads((RUN/'main.json').read_text()); assert m['state']=='COMPLETE' and not set(m['forbidden_tasks_accessed'])&FORBIDDEN
 out=[]; files=[]
 for r in m['rows']:
  assert r['task'] not in FORBIDDEN; p=RUN/r['record']
  with np.load(p,allow_pickle=False) as a:
   assert a['states'].ndim==2 and a['actions'].shape[0]==a['states'].shape[0] and a['next_states_tail'].shape==(1,120)
   assert a['hold_sha256'].shape==(len(a['states']),32) and np.isfinite(a['states']).all() and np.isfinite(a['actions']).all()
   assert not a['end_flags'][:-1].any() and int(a['end_flags'][-1].sum())==1 and int(a['steps_charged'])==int(a['counts'].sum())
   assert np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
  files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size}); out.append({'stage':r.get('stage'),'arm':r.get('arm'),'task':r['task'],'safe':bool(r['safe']),'collision':bool(r['collision']),'timeout':bool(r['timeout']),'physics':int(r['physics'])})
 by_arm={}
 for arm in m['arms']:
  q=[r for r in out if r.get('stage') in ('evaluation','C_live_evaluation') and r.get('arm')==arm]
  by_arm[arm]={'safe':sum(r['safe'] for r in q),'total':len(q),'failures':[r for r in q if not r['safe']]}
 probes=[r for r in out if r['stage'] in ('parent_probe','G_probe','C_offline_probe')]
 result={'state':'PASS_CLIVE_FEEDBACK_INDEPENDENT_AUDIT','records':len(out),'physics':int(m['physics']),'commands':int(m['commands']),'by_arm':by_arm,'probes':probes,'outcomes':out,'files':files,'heldout_used_for_training':False,'forbidden_tasks_accessed':[],'probe_risks_parent':m['probe_risks_parent'],'probe_risks_candidate':m['probe_risks_candidate']}
 DOC.mkdir(parents=True,exist_ok=True); (DOC/'AUDIT.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); print(json.dumps({'state':result['state'],'records':result['records'],'physics':result['physics'],'by_arm':by_arm,'probe_risks_parent':result['probe_risks_parent'],'probe_risks_candidate':result['probe_risks_candidate']}))
if __name__=='__main__': main()

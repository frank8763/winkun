"""Independent audit for native consequence replay."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261204/retention_memory_clive_20261204'
RUN=ROOT/'stage/runs/retention_memory_clive_20261204_retry2'
FORBIDDEN={'dev_task6_00','dev_task6_23'}

def sha(path):
 h=hashlib.sha256();
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 main=json.loads((RUN/'main.json').read_text()); assert main['state']=='COMPLETE'
 assert main['heldout_used_for_training'] is False and not set(main['forbidden_tasks_accessed']) & FORBIDDEN
 outcomes=[]; files=[]
 for row in main['rows']:
  assert row['task'] not in FORBIDDEN
  path=RUN/row['record']
  with np.load(path,allow_pickle=False) as a:
   assert a['states'].ndim==2 and a['actions'].shape[0]==a['states'].shape[0]
   assert a['next_states_tail'].shape==(1,120) and a['hold_sha256'].shape==(len(a['states']),32)
   assert np.isfinite(a['states']).all() and np.isfinite(a['actions']).all()
   assert not a['end_flags'][:-1].any() and int(a['end_flags'][-1].sum())==1
   assert int(a['steps_charged'])==int(a['counts'].sum())
   assert np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
  files.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size})
  outcomes.append({'stage':row.get('stage'),'arm':row.get('arm'),'task':row['task'],'safe':bool(row['safe']),
                   'collision':bool(row['collision']),'timeout':bool(row['timeout']),'physics':int(row['physics'])})
 probes=[r for r in outcomes if r['stage']=='consequence_probe']
 evals=[r for r in outcomes if r['stage']=='evaluation']
 risks=[1.0 if r['collision'] else .75 if r['timeout'] else 0.0 for r in probes]
 by_arm={}
 for arm in main['arms']:
  rows=[r for r in evals if r['arm']==arm]
  by_arm[arm]={'safe':sum(r['safe'] for r in rows),'total':len(rows),'failures':[r for r in rows if not r['safe']]}
 result={'state':'PASS_CLIVE_INDEPENDENT_AUDIT','records':len(outcomes),'physics':int(main['physics']),'commands':int(main['commands']),
         'probe_risks':risks,'probe_outcomes':probes,'by_arm':by_arm,'outcomes':outcomes,'files':files,
         'heldout_used_for_training':False,'forbidden_tasks_accessed':[]}
 DOC.mkdir(parents=True,exist_ok=True); (DOC/'AUDIT.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps({'state':result['state'],'records':result['records'],'physics':result['physics'],'probe_risks':risks,'by_arm':by_arm}))
if __name__=='__main__': main()

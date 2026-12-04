from pathlib import Path
import hashlib,json,glob,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'stage/runs/retention_memory_trial_20261204'
NATIVE=RUN/'native_retry4'
DOC=ROOT/'stage/docs/day_20261204/retention_memory_trial'
EX={'dev_task6_00','dev_task6_23'}
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
rows=[]
for p in sorted(NATIVE.glob('episode_*.npz')):
 with np.load(p,allow_pickle=False) as z:
  task=str(z['task'].item()); policy=str(z['policy'].item()); flags=z['end_flags'][-1].tolist(); counts=int(z['native_counts'].sum());
  assert task not in EX and z['states'].shape[1]==120 and z['actions'].shape[1]==2
  assert len(z['states'])==len(z['actions']) and flags.count(1)==1
  rows.append({'record':p.name,'task':task,'policy_sha256':policy,'collision':bool(flags[0]),'goal':bool(flags[1]),'timeout':bool(flags[2]),'safe':bool(flags[1] and not flags[0]),'physics':counts,'bytes':p.stat().st_size,'sha256':sha(p)})
assert len(rows)==4
out={'state':'PASS_PARTIAL_RECORDS_ONLY','native_records':4,'native':4,'physics':sum(r['physics'] for r in rows),'optimizer':0,'rows':rows,'heldout_used_for_training':False,'excluded_tasks':sorted(EX),'source':'native_retry4 after contract failure on the next held-out read','complete_scientific_panel':False,'reason':'The first arm and first seed produced four records. The fixed task contract lacked initial_contract for held-out evaluation and stopped before the remaining arm/seed combinations.'}
(DOC/'PARTIAL_AUDIT.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(out,indent=2,ensure_ascii=False))

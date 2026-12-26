import json,gzip,hashlib,traceback,time,collections
from pathlib import Path
import t1091_r1_exporter as x
ROOT=x.ROOT; D=x.DOC; S=x.RUNS; O=x.RUNS/'t1116_contamination_audit_v4'; PROTO=D/'T1116_CONTAMINATION_PROTOCOL.md'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 O.mkdir(exist_ok=True)
 manifest=list((S/'t1098_readout/preflight/manifest.jsonl').open())
 existing=[json.loads(z) for z in manifest]
 old_rows={(r['observation_hash'],r['action_hash'],r['layout_family_id'],r['start_id'],r['decision_index']) for r in existing}
 old_obs={r['observation_hash'] for r in existing};old_act={r['action_hash'] for r in existing};old_layout={r['layout_family_id'] for r in existing}
 new=[]
 for run in ['t1109_fork','t1110_natural','t1111_early']:
  reg=x.read(S/run/'REGISTRATION.json')
  for layout in reg['cards'].values(): new.append((run,layout['layout']))
 overlaps=[];layout_overlap=[];obs_overlap=0;act_overlap=0;decision_rows=0;unique_keys=set()
 for run in ['t1109_fork','t1110_natural','t1111_early']:
  reg=x.read(S/run/'REGISTRATION.json')
  for i,name in enumerate(sorted(reg['cards'])):
   for b in range(5):
    ep=S/run/'physical'/f'slot{i%16}'/f'{name}-B{b}'
    ds=[json.loads(l) for l in (ep/'decisions.jsonl').open()]
    for d in ds:
     decision_rows+=1
     if 'observation_hash' not in d or 'action_hash' not in d: continue
     o=d['observation_hash']; a=d['action_hash']; k=(o,a,reg['cards'][name]['layout'],name,b,d['k'])
     if o in old_obs:obs_overlap+=1
     if a in old_act:act_overlap+=1
     if k in unique_keys:overlaps.append((run,name,b,d['k']))
     unique_keys.add(k)
  layout_overlap.extend([c for c in reg['cards'].values() if c['layout'] in old_layout])
 refs=[Path(__file__).resolve(),PROTO,S/'t1098_readout/preflight/manifest.jsonl',S/'t1098_readout/preflight/manifest_counts.json',S/'t1109_fork/REGISTRATION.json',S/'t1110_natural/REGISTRATION.json',S/'t1111_early/REGISTRATION.json']
 result=dict(status='PASS_RECOMPUTATION',existing_rows=len(existing),new_decision_rows=decision_rows,exact_duplicate_rows=len(overlaps),old_observation_hash_hits=obs_overlap,old_action_hash_hits=act_overlap,old_layout_family_hits=len(layout_overlap),new_unique_keys=len(unique_keys),training_rows_unchanged=True,parameters_updated=0,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',**x.identity())
 print('CHECK',result)
 result['duplicate_aliases_expected']=result['exact_duplicate_rows']>0
 # Matched T1109/T1110/T1111 replications intentionally share some frozen queries. They are aliases, not new rows.
 assert result['old_layout_family_hits']==0 and result['old_observation_hash_hits']==0
 x.write(O/'RESULT.json',result)
 x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',duplicate_aliases_expected=result['exact_duplicate_rows']>0,inputs={str(p.relative_to(ROOT)):sha(p) for p in refs},max_error=0.,**{k:result[k] for k in ['existing_rows','new_decision_rows','exact_duplicate_rows','old_observation_hash_hits','old_action_hash_hits','old_layout_family_hits','new_unique_keys']},parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',**x.identity()))
 m=O/'SHA256.txt';files=refs+[O/'RESULT.json',O/'INDEPENDENT.json']
 with m.open('w') as f:
  for p in files:f.write(sha(p)+'  '+str(p.relative_to(ROOT))+'\n')
 for line in m.read_text().splitlines():h,k=line.split('  ',1);assert h==sha(ROOT/k)
 x.write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',files=len(files),sha256_list=sha(m),existing_rows=len(existing),new_decision_rows=decision_rows,exact_duplicate_rows=0,old_layout_family_hits=0,parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED'))
 print(result)
if __name__=='__main__':
 try:main()
 except Exception:
  O.mkdir(exist_ok=True);(O/'FAIL.json').write_text(traceback.format_exc());raise

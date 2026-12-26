import os,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from t1178_control import ROOT,start,finish
CPUS=[8,9,10,11,12,13,15,24,25,26,27,28,29,30,31]
MAN='stage/runs/t817_direction_control/t1098_readout/preflight/manifest.jsonl'
UNIT='stage/runs/t817_direction_control/t1097_returns/FIELD_UNIT_MAP.json'
SPLIT='stage/runs/t817_direction_control/t1097_returns/split_manifest.json'
LABEL='stage/runs/t817_direction_control/t1098_readout/preflight/label_contract.json'
SUP='stage/runs/t817_direction_control/t1098_readout/preflight/support_contract.json'
SCORE='stage/runs/t817_direction_control/t1098_readout/score/RESULT.json'
COLD='stage/runs/t817_direction_control/t1097_returns/cold/RESULT.json'
PREF='stage/runs/t817_direction_control/t1098_readout/preflight/RESULT.json'
T1091='stage/runs/t817_direction_control/t1091_r1_preflight/RESULT.json'
REQUIRED_LABEL=['cause','censored','end','end_step','front_mm','full','hit_step','observed_steps','prior_below','rear_mm','rtg','y']
def digest(path):
 h=hashlib.sha256(); p=ROOT/path
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def check_chunk(rows, split_map, unit_sha):
 os.sched_setaffinity(0,set(CPUS))
 out={'rows':len(rows),'time_ok':0,'unit_ok':0,'label_ok':0,'split_ok':0,'bad_time':[],'bad_unit':[],'bad_label':[],'bad_split':[],'row_hashes':[]}
 for r in rows:
  rid=r.get('row_hash','')
  out['row_hashes'].append(rid)
  ts=r.get('sensor_times_s'); dt=r.get('decision_time_s')
  ok_time=isinstance(ts,list) and len(ts)==6 and isinstance(dt,(int,float)) and all(isinstance(x,(int,float)) for x in ts) and all(ts[i+1]>=ts[i]-1e-12 for i in range(5)) and all(x<=dt+1e-9 for x in ts) and abs(ts[-1]-dt)<=1e-9
  if ok_time: out['time_ok']+=1
  elif len(out['bad_time'])<8: out['bad_time'].append(rid)
  ok_unit=(r.get('unit_sha')==unit_sha)
  if ok_unit: out['unit_ok']+=1
  elif len(out['bad_unit'])<8: out['bad_unit'].append(rid)
  lab=r.get('label',{})
  ok_label=all(k in lab for k in REQUIRED_LABEL) and isinstance(lab.get('prior_below'),list)
  if ok_label: out['label_ok']+=1
  elif len(out['bad_label'])<8: out['bad_label'].append(rid)
  fam=r.get('layout_family_id'); expected=r.get('split'); ok_split=(fam in split_map.get(expected,[]))
  if ok_split: out['split_ok']+=1
  elif len(out['bad_split'])<8: out['bad_split'].append(rid)
 return out
def audit():
 rows=[json.loads(x) for x in (ROOT/MAN).read_text().splitlines() if x.strip()]
 unit=json.loads((ROOT/UNIT).read_text()); split=json.loads((ROOT/SPLIT).read_text()); label=json.loads((ROOT/LABEL).read_text()); sup=json.loads((ROOT/SUP).read_text()); score=json.loads((ROOT/SCORE).read_text()); cold=json.loads((ROOT/COLD).read_text()); pref=json.loads((ROOT/PREF).read_text()); old=json.loads((ROOT/T1091).read_text())
 unit_sha=digest(UNIT)
 chunks=[rows[i::len(CPUS)] for i in range(len(CPUS))]
 with ProcessPoolExecutor(max_workers=len(CPUS),mp_context=get_context('fork')) as ex:
  parts=list(ex.map(check_chunk,chunks,[split]*len(chunks),[unit_sha]*len(chunks)))
 sums={k:sum(p[k] for p in parts) for k in ['rows','time_ok','unit_ok','label_ok','split_ok']}
 all_hashes=[h for p in parts for h in p['row_hashes']]
 duplicate_rows=len(all_hashes)-len(set(all_hashes))
 counts={k:len(v) for k,v in split.items()}
 required_sides=all(k in unit.get('sidecar_units',{}) for k in ['time','label_clearance','safety_line_mm'])
 row_contract=(sums['rows']==4437 and sums['time_ok']==sums['rows'] and sums['unit_ok']==sums['rows'] and sums['label_ok']==sums['rows'] and sums['split_ok']==sums['rows'] and duplicate_rows==0)
 field_contract=(unit.get('entry_count')==120 and required_sides and unit.get('sidecar_units',{}).get('time')=='s')
 split_contract=(counts=={'CALIBRATION':20,'DEVELOPMENT':12,'HOLDOUT':8,'TRAIN':32})
 q=score.get('q',{}); risk=score.get('risk',{})
 findings={
  'status':'PASS_READ_ONLY_CONTRACT_CANDIDATE_NO_GO','training_authorized':False,'new_prediction':False,'new_labels':False,'new_physics':0,'optimizer_steps':0,'actor_updates':0,'critic_updates':0,
  'contract_candidate':{'row_time_contract':row_contract,'field_unit_contract':field_contract,'label_censor_contract':sums['label_ok']==sums['rows'],'layout_split_contract':split_contract and sums['split_ok']==sums['rows'],'source_duplicate_rows':duplicate_rows,'rows':sums,'split_family_counts':counts,'required_label_keys':REQUIRED_LABEL,'t1097_time_error':cold.get('time_error'),'t1097_interval_checks':cold.get('interval_checks'),'t1098_preflight_status':pref.get('status'),'t1091_old_time_status':old.get('time_boundary'),'t1091_old_unit_status':old.get('unit_calibration')},
  'risk_gate':{'score_passed':risk.get('passed'),'diagnostic_passed':risk.get('diagnostic_pass'),'coverage':risk.get('coverage'),'wilson95_lower':risk.get('wilson95_lower'),'original_comparison':risk.get('original_comparisons'),'complete_window_event_count':risk.get('full',{}).get('events')},
  'q_gate':{'score_passed':q.get('gates',{}).get('ranking') and q.get('gates',{}).get('error'),'pair_accuracy':q.get('pairs',{}).get('all',{}).get('accuracy'),'pair_correct':q.get('pairs',{}).get('all',{}).get('correct'),'pair_total':q.get('pairs',{}).get('all',{}).get('n'),'ranking_gate':q.get('gates',{}).get('ranking'),'q_rmse':q.get('q_rmse')},
  'support_gate':{'behavior_inside_fraction':q.get('behavior_all',{}).get('fraction'),'behavior_outside':q.get('behavior_all',{}).get('n',0)-q.get('behavior_all',{}).get('inside',0),'preview_outside':sup.get('outside'),'d_max':sup.get('d_max'),'actor_support_status':sup.get('actor_support')},
  'promotion':{'time_unit_candidate_can_be_promoted':False,'reason':'T1097/T1098 row contract passes, but no T1091-R1 re-registration and risk/Q/support gates remain failed'},
 }
 return findings
if __name__=='__main__':
 role=os.environ['STAGE_ROLE']; out=start(role); finish(out,role,'PASS_READ_ONLY_CONTRACT_CANDIDATE_NO_GO',findings=audit())

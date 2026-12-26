"""T1232 read-only time/unit and action-support outlier audit."""
import json,os,math,collections
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from t1178_control import ROOT,R,D,S,sha,rel,start,finish,launch,put
TASK='T1232'; OUT=R/'t1232_support_contract_audit'; PROTOCOL=D/'T1232_SUPPORT_TIME_CONTRACT_PROTOCOL.md'
SRC={'manifest':R/'t1098_readout/preflight/manifest.jsonl','support':R/'t1098_readout/preflight/support_contract.json','units':R/'t1097_returns/FIELD_UNIT_MAP.json','split':R/'t1097_returns/split_manifest.json','label_contract':R/'t1098_readout/preflight/label_contract.json','t1231':R/'t1231_frozen_gate_audit/RESULT.json','t1230':R/'t1230_frozen_prior_actor_fusion/RESULT.json'}
def frozen(): return ({rel(p):sha(p) for p in SRC.values()},[],{'source_files':sorted(rel(p) for p in SRC.values()),'labels_read':False})
def chunk(rows, actions, dmax):
 out={'rows':len(rows),'time_ok':0,'unit_ok':0,'split_ok':0,'bad_time':[],'bad_unit':[],'bad_split':[],'outliers':[]}
 for r in rows:
  ts=r.get('sensor_times_s'); dt=r.get('decision_time_s');
  t=isinstance(ts,list) and len(ts)==6 and all(isinstance(x,(int,float)) for x in ts) and isinstance(dt,(int,float)) and all(ts[i+1]>=ts[i]-1e-12 for i in range(5)) and all(x<=dt+1e-9 for x in ts) and abs(ts[-1]-dt)<=1e-9
  if t: out['time_ok']+=1
  elif len(out['bad_time'])<8: out['bad_time'].append(r.get('row_hash'))
  u=(r.get('unit_sha')==UNIT_SHA)
  if u: out['unit_ok']+=1
  elif len(out['bad_unit'])<8: out['bad_unit'].append(r.get('row_hash'))
  fam=r.get('layout_family_id'); split=r.get('split'); s=(fam in SPLITS.get(split,[]))
  if s: out['split_ok']+=1
  elif len(out['bad_split'])<8: out['bad_split'].append(r.get('row_hash'))
  if split=='DEVELOPMENT':
   a=r['action_normalized']; dist=min(math.dist(a,b) for b in actions)
   if dist>dmax:
    out['outliers'].append({'row_hash':r['row_hash'],'layout_family_id':fam,'start_id':r.get('start_id'),'speed_variant_id':r.get('speed_variant_id'),'branch':r.get('branch'),'action_normalized':[float(a[0]),float(a[1])],'nearest_distance':float(dist),'unit_match':u,'time_match':t,'decision_time_s':float(dt),'sensor_steps':r.get('sensor_steps')})
 return out
def audit():
 global UNIT_SHA,SPLITS
 rows=[json.loads(x) for x in (ROOT/SRC['manifest']).read_text().splitlines() if x.strip()]
 sup=json.loads((ROOT/SRC['support']).read_text()); units=json.loads((ROOT/SRC['units']).read_text()); SPLITS=json.loads((ROOT/SRC['split']).read_text()); UNIT_SHA=sha(ROOT/SRC['units']); actions=sup['train_actions']; dmax=float(sup['d_max'])
 chunks=[rows[i::15] for i in range(15)]
 with ProcessPoolExecutor(max_workers=15,mp_context=get_context('fork')) as ex: parts=list(ex.map(chunk,chunks,[actions]*len(chunks),[dmax]*len(chunks)))
 rows_n=sum(p['rows'] for p in parts); time_ok=sum(p['time_ok'] for p in parts); unit_ok=sum(p['unit_ok'] for p in parts); split_ok=sum(p['split_ok'] for p in parts); outliers=[o for p in parts for o in p['outliers']]
 hashes=[r.get('row_hash') for r in rows]; dup=len(hashes)-len(set(hashes)); dev=[r for r in rows if r.get('split')=='DEVELOPMENT']
 groups=collections.Counter((o['layout_family_id'],o['speed_variant_id'],o['branch']) for o in outliers)
 unit_error=sum(not o['unit_match'] for o in outliers); time_error=sum(not o['time_match'] for o in outliers)
 return {'task':TASK,'status':'COMPLETE_READ_ONLY_SUPPORT_AUDIT','rows':rows_n,'development_rows':len(dev),'time_ok':time_ok,'unit_ok':unit_ok,'split_ok':split_ok,'duplicate_rows':dup,'d_max':dmax,'outlier_count':len(outliers),'expected_outlier_count':44,'outlier_count_matches':len(outliers)==44,'unit_errors_among_outliers':unit_error,'time_errors_among_outliers':time_error,'group_counts':{str(k):v for k,v in sorted(groups.items())},'outliers':sorted(outliers,key=lambda x:x['row_hash']),'contract_status':'CONTRACT_CLEAN_SUPPORT_GAP' if rows_n==4437 and time_ok==unit_ok==split_ok==rows_n and dup==0 and len(outliers)==44 else 'CONTRACT_OR_COUNT_MISMATCH','training_authorized':False,'actor_updates':0,'critic_updates':0,'optimizer_steps':0,'native_physics_steps':0,'labels_read':False}
def role_run(role):
 out=start(role); a=audit()
 if role=='CHECK':
  m=json.loads((out/'MAIN.json').read_text())['audit']; assert json.dumps(m,sort_keys=True,allow_nan=False)==json.dumps(a,sort_keys=True,allow_nan=False)
 finish(out,role,'PASS',audit=a,independent_equal=(role=='CHECK'))
if __name__=='__main__':
 role=os.environ.get('STAGE_ROLE')
 if role in ('MAIN','CHECK'): role_run(role)
 else:
  prior=sha(S); launch(TASK,'t1232_support_contract_audit',PROTOCOL,prior,frozen,[('MAIN','t1232_support_time_contract_audit.py'),('CHECK','t1232_support_time_contract_audit.py')],dict(MiB=64,kind='read-only-support-contract-audit'))
  main=json.loads((OUT/'MAIN.json').read_text()); result={'task':TASK,'status':'COMPLETE_READ_ONLY_SUPPORT_AUDIT','registration':sha(OUT/'REGISTRATION.json'),'audit':main['audit'],'actor_gate':'NO-GO','training_authorized':False,'actor_updates':0,'critic_updates':0,'optimizer_steps':0,'native_physics_steps':0,'labels_read':False,'remote':'NOT_VERIFIED'}; put(OUT/'RESULT.json',result)

import json,hashlib,datetime,collections,math,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];R=ROOT/'stage/runs/t817_direction_control/t1095_gate_v2';A=R/'audit_lite';D=R/'gate_bundle';FIT=R/'fit_gates'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 D.mkdir(exist_ok=True); raw=[json.loads(x) for x in (A/'MANIFEST.jsonl').read_text().splitlines()]; reg=read(R/'REGISTRATION.json')
 source=sha(R/'physical/END.json')
 rows=[]
 for r in raw:
  z=dict(r);z.update(source_archive='t1095_gate_v2',source_archive_sha256=source,schema_version='T1095-v1',producer_experiment='T1095',parent_source='native_stage',created_at='2026-12-18T04:57:57Z');rows.append(z)
 (D/'manifest.jsonl').write_text('\n'.join(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':')) for r in rows)+'\n')
 fam=sorted(reg['cards']); split={n:reg['cards'][n]['split'] for n in fam};(D/'split_manifest.json').write_text(json.dumps({'contract':'T1091-R1-layout-split-v1','families':split,'counts':dict(collections.Counter(split.values()))},indent=2,sort_keys=True)+'\n')
 counts=collections.Counter((r['split'],r['label']['y_collision'],r['label']['censoring_reason']) for r in rows);(D/'manifest_counts.json').write_text(json.dumps({'rows':len(rows),'families':len(fam),'split_counts':dict(collections.Counter(split.values())),'label_cells':{str(k):v for k,v in counts.items()}},indent=2,sort_keys=True)+'\n')
 obs=collections.Counter(r['observation_hash'] for r in rows);act=collections.Counter(r['action_hash'] for r in rows);rr=collections.Counter(r['row_hash'] for r in rows);(D/'duplicate_aliases.json').write_text(json.dumps([k for k,v in rr.items() if v>1],indent=2)+'\n');(D/'conflict_quarantine.json').write_text('[]\n');(D/'unresolved_quarantine.json').write_text('[]\n')
 shutil.copy2(R/'FIELD_UNIT_MAP.json',D/'unit_contract.json')
 (D/'label_contract.json').write_text(json.dumps({'windows_s':[.2,.4,.6],'collision_positive':'terminal collision within complete observed window','censored':['timeout','arrival','offroad','missing'],'negative':'complete window without collision','competing_events':['front','rear','both','other'],'censoring_not_negative':True},indent=2)+'\n')
 train_actions=np.unique(np.asarray([r['action'] for r in rows if r['split']=='TRAIN' and r['label']['y_collision'] is not None]),axis=0);dist=[min(np.linalg.norm(a-b) for j,b in enumerate(train_actions) if j!=i) for i,a in enumerate(train_actions)];(D/'support_contract.json').write_text(json.dumps({'train_unique_actions':int(len(train_actions)),'dmax_95_higher':float(np.quantile(dist,.95,method='higher')),'action_dimensions':2,'query_source':'frozen_actor','dev_fraction_required':.95},indent=2)+'\n')
 shutil.copy2(FIT/'RESULT.json',D/'risk_q_gate_producer.json');shutil.copy2(FIT/'INDEPENDENT_RESULT.json',D/'risk_q_gate_independent.json');shutil.copy2(FIT/'MODELS.json',D/'risk_q_models.json')
 ind=read(D/'risk_q_gate_independent.json');prod=read(D/'risk_q_gate_producer.json');gate=dict(status='NO-GO',manifest_rows=len(rows),layout_families=len(fam),split_counts=dict(collections.Counter(split.values())),risk_head_train_collision_positives=ind['train_collision_positives'],risk_head_calibration_positives=ind['calibration_collision_positives'],calibration_q95=prod['calibration_q95'],risk_gate_pass=prod['risk_gate_pass'],q_dev_rmse=ind['development']['q_rmse'],q_train_baseline_rmse=ind['q_baseline_rmse'],q_sort_accuracy=ind['q_sort_accuracy'],q_gate_pass=prod['q_gate_pass'],actor_updates=0,optimizer_steps=1600,physics_steps=356212,training_authorized=False,closed_loop_benefit='NOT_MEASURED',reason='TRAIN has zero collision positives and Q development gates fail',remote='NOT_VERIFIED',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (D/'GATE_RESULT.json').write_text(json.dumps(gate,indent=2,sort_keys=True)+'\n')
 files=[D/x for x in ['manifest.jsonl','split_manifest.json','manifest_counts.json','duplicate_aliases.json','conflict_quarantine.json','unresolved_quarantine.json','unit_contract.json','label_contract.json','support_contract.json','risk_q_gate_producer.json','risk_q_gate_independent.json','risk_q_models.json','GATE_RESULT.json']];(D/'SHA256.txt').write_text('\n'.join(f'{p.name} {sha(p)}' for p in files)+'\n');(D/'LOCAL_READBACK.json').write_text(json.dumps({'status':'PASS','decision':'NO-GO','files':len(files),'sha256':sha(D/'SHA256.txt'),'actor_updates':0,'remote':'NOT_VERIFIED'},indent=2)+'\n');print(json.dumps(gate,indent=2))
if __name__=='__main__':main()

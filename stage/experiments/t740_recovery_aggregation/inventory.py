"""Bounded read-only asset inventory; zero model/gradient/native work."""
from pathlib import Path
import os,json,gzip,time,hashlib,numpy as np
R=Path(__file__).resolve().parents[3];D=R/'stage/docs/overnight_20261126_27/t740'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(folder):
 assert read(folder/'audit.json')['state']=='PASS'
 return {r['job_id']:r for r in map(json.loads,gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()) if not r.get('exact')}
def main():
 os.sched_setaffinity(0,{15});started=time.time();deadline=started+120
 assert not (D/'FIXED_ASSIGNMENT.json').exists()
 done=read(R/'stage/docs/day_20261126/t739/FINALIZER_DONE.json');sealed=read(R/'stage/runs/t739_accepted_step/SEALED.json');assert done['actual_science_driver_helper_workers_exit']
 ids=sealed['scientific_pids']+[read(R/'stage/runs/t739_accepted_step/DRIVER_STARTED.json')['pid'],read(R/'stage/docs/day_20261126/t739/FINALIZER_STARTED.json')['pid']]
 assert not any(Path('/proc',str(i)).exists() for i in ids)
 p=read(R/'stage/runs/t735_plastic_acquisition/protocol.json');p.update(read(p['_study_data']['path']))
 fixed={x['id']:x for x in p['assignment']};bc=rows(R/'stage/runs/t736_frozen_acquisition_probe/bc');items=[]
 for demo in p['demo_sources']:
  assert time.time()<deadline;jid=demo['id'];original=fixed[jid];teacher=original['teacher'];b=bc[jid]
  assert sha(demo['path'])==demo['sha256']==teacher['sha256'] and demo['path']==teacher['path']
  for r in [b,teacher]:assert sha(r['path'])==r['sha256'] and sha(r['request']['model'])==r['loaded_model_sha256']
  for key in ['initial_native_integration','scene_sha256','task_goal_xy']:assert b['array_hashes'][key]==teacher['array_hashes'][key]
  with np.load(b['path'],allow_pickle=False) as f:bp=f['poses'].copy();bcnt=f['native_counts'].copy();be=f['end_flags'].copy()
  with np.load(teacher['path'],allow_pickle=False) as f:tp=f['poses'].copy();tc=f['native_counts'].copy();te=f['end_flags'].copy()
  bt=np.r_[0,np.cumsum(bcnt[:-1])];tt=np.r_[0,np.cumsum(tc[:-1])];by={int(t):i for i,t in enumerate(tt)};first=None;ti=None;distance=None
  for i,t in enumerate(bt):
   if i<=0 or int(t) not in by:continue
   j=by[int(t)]
   if j<=0 or be[:i].any() or te[:j].any():continue
   dist=float(np.linalg.norm(bp[i,:2]-tp[j,:2]))
   if dist>=.01:first=i;ti=j;distance=dist;break
  items.append(dict(id=jid,assigned_teacher=demo['source_teacher'],baseline=b,teacher=teacher,recovery_first=first,teacher_reference_decision=ti,equal_native_prefix_steps=int(bt[first]) if first is not None else None,first_XY_distance=distance,BC_safe=bool(b['success'] and not b['collision'] and not b.get('field_boundary')),predeclared_fallback='second_original_nominal_slot_if_recovery_not_verified_safe',initial_scene_native_goal_exact=True))
 assert len(items)==12 and len({x['id'] for x in items})==12
 payload=dict(state='FIXED_BC_OCCUPANCY_ASSIGNMENT_NO_NEW_RECOVERY',rows=items,ids=12,points_available=sum(x['recovery_first'] is not None for x in items),BC_safe=sum(x['BC_safe'] for x in items),teacher_counts={t:sum(x['assigned_teacher']==t for x in items) for t in ['compact','replay50']},maximum_recovery_and_exact_physics=sum(2*x['baseline']['request']['job']['case']['step_cap'] for x in items if x['recovery_first'] is not None),threshold_XY_m=.01,new_native=0,new_model_forward=0,new_gradients=0,new_optimizer=0,elapsed_seconds=time.time()-started)
 (D/'FIXED_ASSIGNMENT.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
 summary={k:v for k,v in payload.items() if k!='rows'};print(json.dumps(summary))
 if 'job_file_bounds' in p:
  print('full601_all_exact_structural_bytes',sum(sum(p['job_file_bounds'][j['id']] for j in v['jobs']+v['exact_jobs']) for v in p['panels'].values()))
if __name__=='__main__':main()

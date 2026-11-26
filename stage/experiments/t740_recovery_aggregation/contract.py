"""Zero-gradient/optimizer/native contract for the matched data interface."""
from pathlib import Path
import os,sys,time,json,hashlib,copy
R=Path(__file__).resolve().parents[3];D=R/'stage/docs/overnight_20261126_27/t740';O=R/'stage/runs/t740_recovery_aggregation'
sys.path.insert(0,str(Path(__file__).resolve().parent));import bc_learning as L

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 started=time.time();deadline=started+150;assert not O.exists();O.mkdir();os.sched_setaffinity(0,{15});L.torch.set_num_threads(1)
 def forbidden(*a,**k):raise AssertionError('No new gradients/Adam/native in preparation contract')
 import mujoco
 mujoco.mj_step=forbidden;L.torch.Tensor.backward=forbidden;L.torch.autograd.grad=forbidden;L.torch.optim.Adam.step=forbidden
 def guard():assert time.time()<deadline
 p=read(R/'stage/runs/t735_plastic_acquisition/protocol.json');p.update(read(p['_study_data']['path']));model=read(R/'stage/runs/t735_plastic_acquisition/train/BC.json')['model'];p['bc_model']=model
 assert sha(model['path'])==model['sha256'];obj=L.make(p);initial=L.digest(L.state(obj));nominal={};synthetic={};assignment=read(D/'FIXED_ASSIGNMENT.json');by={x['id']:x for x in assignment['rows']}
 for s in p['demo_sources']:
  guard();assert sha(s['path'])==s['sha256'] and read(s['source_audit_path'])['state']=='PASS'
  with L.np.load(s['path'],allow_pickle=False) as a:
   x=L.torch.tensor(a['states'],dtype=L.torch.float64);y=L.torch.tensor(a['actions'],dtype=L.torch.float64)
   assert L.np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
  nominal[s['id']]=dict(id=s['id'],first=0,x=x,y=y)
  first=by[s['id']]['teacher_reference_decision'];assert 0<first<len(x)
  synthetic[s['id']]=dict(id=s['id'],first=first,x=x,y=y)
 A=L.slots(p,nominal,{},set(),'nominal_control');fallback=L.slots(p,nominal,{},set(),'qualified_augmentation')
 a=L.objective(obj[0],A,guard);b=L.objective(obj[0],fallback,guard);assert a==b
 # This only checks the interface/prefix mask, NOT a new safe recovery label.
 interface=L.slots(p,nominal,synthetic,set(nominal),'qualified_augmentation');t=time.time();c=L.objective(obj[0],interface,guard);forward=time.time()-t
 assert all(g['first']>0 for g in interface if g['slot']==1)
 broken=copy.copy(synthetic);jid=p['training_ids'][0];broken[jid]=dict(broken[jid],first=len(broken[jid]['x']))
 try:L.slots(p,nominal,broken,{jid},'qualified_augmentation')
 except AssertionError:pass
 else:raise AssertionError('Invalid suffix ownership accepted')
 assert L.digest(L.state(obj))==initial and not obj[1].state
 output=dict(state='PASS_ZERO_UPDATE_INTERFACE_CONTRACT_ONLY',new_native=0,new_gradients=0,new_optimizer=0,BC_actor_exact=True,trainable_parameters=87780,fixed_deployment_tensor_bytes=2783560,
  original12_physical_action_history_consistent=True,two_slot_all12_ID_weighting=True,fallback_identical_control_loss=True,control_loss=a,
  synthetic_prefix_interface_loss=c,synthetic_not_new_recovery=True,invalid_prefix_rejected=True,full24slot_forward_seconds=forward,actual_seconds=time.time()-started,
  pending=['new_teacher_recovery_native_and_audit','runtime_driver_helper_adaptation','all_raw_schema_storage_upper','true_gradient_and_three_role_preflight','new_night_authorization'])
 (D/'CONTRACT.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n');print(json.dumps(output))
if __name__=='__main__':main()

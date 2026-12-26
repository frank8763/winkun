from t1178_control import *
import json, numpy as np, math
def s(x):return int(x>1e-10)-int(x< -1e-10)
def e(v): 
 a=np.asarray(v,float); return dict(n=int(a.size),mae=float(np.mean(abs(a))),rmse=float(np.sqrt(np.mean(a*a))),max=float(np.max(abs(a))))
def run():
 out=start('RESULT'); a=load(out/'INDEPENDENT.json'); b=load(out/'MAIN.json')
 assert a['read_main'] is False and b['read_main'] is True and a['wall_ns']<b['wall_ns']
 assert a['changed'].keys()==b['changed'].keys()
 stat={'exact':0,'numeric':0,'max_error':0.}
 for k in a['changed']:
  x=a['changed'][k];y=b['changed'][k]
  assert len(x)==len(y)
  for u,v in zip(x,y):
   assert abs(u-v)<=1e-9;stat['numeric']+=1;stat['max_error']=max(stat['max_error'],abs(u-v))
 current=load(R/'t1191_cross_beat_progress/RESULT.json')['groups']
 changed=a['changed']; steer=[k for k in changed if k.endswith(('01','23'))]
 prior_correct=current['correct']; wrong=current['current_wrong']; persistent=current['focus_persistent']
 def evalset(keys):
  return dict(n=len(keys),correct=sum(s(changed[k][7])==s(changed[k][0])!=0 for k in keys),
              ties=sum(s(changed[k][7])==0 for k in keys))
 harm=[k for k in prior_correct if s(changed[k][7])!=s(changed[k][0])]
 fix=[k for k in wrong if s(changed[k][7])==s(changed[k][0])!=0]
 per_fold={}
 for j in range(5):
  ks=[k for k in steer if a['folds'][changed[k][0]]==j and a['folds'][changed[k][1]]==j]
  per_fold[str(j)]=evalset(ks)
 res=dict(cpu_sha=a['forecast'],main_sha=b['forecast'],comparison=stat,all=evalset(list(changed)),
   steer=evalset(steer),drive=evalset([k for k in changed if k.endswith(('02','13'))]),
   diagonal=evalset([k for k in changed if k.endswith(('03','12'))]),folds=per_fold,
   prior_correct_count=len(prior_correct),prior_correct_loss=harm,new_fixed=fix,
   persistent_count=len(persistent),persistent_fixed=[k for k in persistent if k in fix],
   focus=wrong,persistent=persistent,focus_F0035=[k for k in wrong if 'F0035' in k],
   eligibility=dict(hard_gates='NOT_EVALUATED',actor_gate='NO-GO',method='diagnostic-only'))
 finish(out,'RESULT','RECONCILED',comparison=stat,findings=res,labels_read=True,training_authorized=False,
        actor_gate='NO-GO',physics=0,optimizer_steps=0,policy_queries=0,
        direction='UNRESOLVED',closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED')
if __name__=='__main__':run()

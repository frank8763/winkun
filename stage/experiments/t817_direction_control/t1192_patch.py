from t1178_control import *
import numpy as np, json
def s(x):return int(x>1e-10)-int(x< -1e-10)
def e(v): 
 a=np.asarray(v,float);return dict(n=int(a.size),mae=float(np.mean(abs(a))),rmse=float(np.sqrt(np.mean(a*a))),max=float(np.max(abs(a))))
def run():
 with locked():
  out=R/'t1192_longitudinal_forecast'; assert (out/'MAIN.json').exists() and not (out/'RESULT.json').exists()
  h=health(); A=load(out/'INDEPENDENT.json')['findings']; B=load(out/'MAIN.json')['findings']; assert A['changed'].keys()==B['changed'].keys()
  stat={'exact':0,'numeric':0,'max_error':0.}
  for k in A['changed']:
   for x,y in zip(A['changed'][k],B['changed'][k]): assert abs(x-y)<=1e-9;stat['numeric']+=1;stat['max_error']=max(stat['max_error'],abs(x-y))
  prior=load(R/'t1191_cross_beat_progress/RESULT.json')['groups']; ch=A['changed']; steer=[k for k in ch if k.endswith(('01','23'))]
  def ev(keys):return dict(n=len(keys),correct=sum(s(ch[k][7])==s(ch[k][0])!=0 for k in keys),ties=sum(s(ch[k][7])==0 for k in keys))
  harm=[k for k in prior['correct'] if s(ch[k][7])!=s(ch[k][0])]; fix=[k for k in prior['current_wrong'] if s(ch[k][7])==s(ch[k][0])!=0]
  result=dict(cpu_sha=load(out/'INDEPENDENT.json')['forecast'],main_sha=load(out/'MAIN.json')['forecast'],comparison=stat,all=ev(list(ch)),steer=ev(steer),drive=ev([k for k in ch if k.endswith(('02','13'))]),diagonal=ev([k for k in ch if k.endswith(('03','12'))]),prior_correct_count=len(prior['correct']),prior_correct_loss=harm,new_fixed=fix,persistent_count=len(prior['focus_persistent']),persistent_fixed=[k for k in prior['focus_persistent'] if k in fix],focus=prior['current_wrong'],persistent=prior['focus_persistent'],focus_F0035=[k for k in prior['current_wrong'] if 'F0035' in k],eligibility=dict(hard_gates='NOT_EVALUATED',actor_gate='NO-GO',method='diagnostic-only'))
  put(out/'RESULT.json',dict(**BASE,**h,role='RESULT',status='RECONCILED_REPAIR',registration=sha(out/'REGISTRATION.json'),findings=result,comparison=stat,training_authorized=False,resource_end=health()))
  put(out/'CLOSEOUT_REPAIR.json',dict(**BASE,**health(),registration=sha(out/'REGISTRATION.json'),failure_preserved=True,repair='deterministic post-failure reconciliation only',attempts=dict(COLD5=1,MAIN5=1,INDEPENDENT=1,MAIN=0,RESULT=0)))
  print(json.dumps(dict(status='REPAIRED_NO_RERUN',comparison=stat,all=result['all'],steer=result['steer'],harm=len(harm),fixed=len(fix),F0035=result['focus_F0035']),ensure_ascii=False))
if __name__=='__main__':run()

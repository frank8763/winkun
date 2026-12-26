from t1178_control import *
import numpy as np, json, hashlib
def s(x): return int(x>1e-10)-int(x< -1e-10)
def run():
 with locked():
  out=R/'t1192_longitudinal_forecast'; assert (out/'FAILURE_1797749599389983997.json').exists()
  assert (out/'MAIN5.json').is_file() and not (out/'MAIN.json').exists()
  h=health(); arr=np.load(out/'MAIN5.npy',allow_pickle=False); assert arr.shape==(572,400)
  names=sorted(load(out/'MAIN5.json')['findings']); assert names==sorted(load(out/'COLD5.json')['findings'])
  f={n:int(hashlib.sha256(('T1192-fold-v1|'+n.split('-B')[0]).encode()).hexdigest(),16)%5 for n in names}
  score=load(R/'t1185_wheel_score/MAIN.json')['findings']; pairs=score['pairs']; assert len(pairs)==858
  rows={n:dict(fold=f[n],first=float(arr[i,:100].sum()*80),continuation=float(arr[i,100:].sum()*80),full=float(arr[i,-1]*80)) for i,n in enumerate(names)}
  changed={};segments={}
  for k,v in pairs.items():
   low,high=v[0]; d=rows[high]['full']-rows[low]['full']; old=list(v[1]); new=list(old); new[7]+=d; new[8]+=d
   changed[k]=new; segments[k]=dict(fold_low=f[low],fold_high=f[high],full=d,old_progress=old[6],new_progress=old[6]+d)
  prior=load(R/'t1191_cross_beat_progress/RESULT.json')['groups']; steer=[k for k in pairs if k.endswith(('01','23'))]
  def ev(keys): return dict(n=len(keys),correct=sum(s(changed[k][7])==s(changed[k][0])!=0 for k in keys),ties=sum(s(changed[k][7])==0 for k in keys))
  harm=[k for k in prior['correct'] if s(changed[k][7])!=s(changed[k][0])]
  d=dict(folds=f,rows=rows,segments=segments,changed=changed,groups={'all':ev(list(pairs)),'steer':ev(steer)},prior_correct_loss=harm,previous_wrong=prior['current_wrong'],persistent=prior['focus_persistent'])
  put(out/'MAIN.json',dict(**BASE,**h,role='MAIN',status='SCORED_CUDA_REPAIR',registration=sha(out/'REGISTRATION.json'),read_main=True,labels_read=True,forecast=sha(out/'MAIN5.npy'),findings=d,device=DEVICE,resource_end=health()))
  a=load(out/'INDEPENDENT.json'); b=load(out/'MAIN.json'); assert a['changed'].keys()==b['findings']['changed'].keys()
  stat={'exact':0,'numeric':0,'max_error':0.}
  for k in a['changed']:
   for x,y in zip(a['changed'][k],b['findings']['changed'][k]): assert abs(x-y)<=1e-9;stat['numeric']+=1;stat['max_error']=max(stat['max_error'],abs(x-y))
  ch=a['changed']; harm=[k for k in prior['correct'] if s(ch[k][7])!=s(ch[k][0])]; fix=[k for k in prior['current_wrong'] if s(ch[k][7])==s(ch[k][0])!=0]
  result=dict(cpu_sha=a['forecast'],main_sha=sha(out/'MAIN5.npy'),comparison=stat,all=ev(list(ch)),steer=ev(steer),drive=ev([k for k in ch if k.endswith(('02','13'))]),diagonal=ev([k for k in ch if k.endswith(('03','12'))]),prior_correct_count=len(prior['correct']),prior_correct_loss=harm,new_fixed=fix,persistent_count=len(prior['focus_persistent']),persistent_fixed=[k for k in prior['focus_persistent'] if k in fix],focus=prior['current_wrong'],persistent=prior['focus_persistent'],focus_F0035=[k for k in prior['current_wrong'] if 'F0035' in k],eligibility=dict(hard_gates='NOT_EVALUATED',actor_gate='NO-GO',method='diagnostic-only'))
  put(out/'RESULT.json',dict(**BASE,**h,role='RESULT',status='RECONCILED_REPAIR',registration=sha(out/'REGISTRATION.json'),findings=result,comparison=stat,training_authorized=False,resource_end=health()))
  put(out/'CLOSEOUT_REPAIR.json',dict(**BASE,**health(),registration=sha(out/'REGISTRATION.json'),failure_preserved=True,repair='deterministic post-failure reconciliation only',attempts=dict(COLD5=1,MAIN5=1,INDEPENDENT=1,MAIN=0,RESULT=0)))
  print(json.dumps(dict(status='REPAIRED_NO_RERUN',comparison=stat,all=result['all'],steer=result['steer'],harm=len(harm),fixed=len(fix),F0035=result['focus_F0035']),ensure_ascii=False))
if __name__=='__main__':run()

from t1178_control import *
import numpy as np, hashlib, json
def s(x):return int(x>1e-10)-int(x< -1e-10)
def err(v):
 a=np.asarray(v,float);return dict(n=int(a.size),mae=float(np.mean(abs(a))),rmse=float(np.sqrt(np.mean(a*a))),max=float(np.max(abs(a))))
def run():
 with locked():
  out=R/'t1192_longitudinal_forecast'; assert not (out/'CORRECTED_RESULT.json').exists()
  h=health(); arr=np.load(out/'COLD5.npy',allow_pickle=False); arr2=np.load(out/'MAIN5.npy',allow_pickle=False); assert np.array_equal(arr,arr2)
  names=sorted(load(out/'COLD5.json')['findings']); assert len(names)==572
  folds={n:int(hashlib.sha256(('T1192-fold-v1|'+n.split('-B')[0]).encode()).hexdigest(),16)%5 for n in names}
  score=load(R/'t1185_wheel_score/INDEPENDENT.json')['findings'];pairs=score['pairs'];assert len(pairs)==858
  # correction[99] is the end of the 100-step first segment. correction[-1]
  # is the end of the frozen 400-step horizon. No labels are consulted here.
  row={n:dict(fold=folds[n],first=80*float(arr[i,99]),continuation=80*float(arr[i,-1]-arr[i,99]),full=80*float(arr[i,-1])) for i,n in enumerate(names)}
  changed={};segments={}
  for k,v in pairs.items():
   lo,hi=v[0];df=row[hi]['first']-row[lo]['first'];dc=row[hi]['continuation']-row[lo]['continuation'];d=df+dc
   old=list(v[1]);new=list(old);new[7]+=d;new[8]+=d
   changed[k]=new;segments[k]=dict(fold_low=folds[lo],fold_high=folds[hi],first=df,continuation=dc,full=d,old_progress=old[6],new_progress=old[6]+d,old_q=old[7],new_q=new[7])
  prior=load(R/'t1191_cross_beat_progress/RESULT.json')['groups'];steer=[k for k in pairs if k.endswith(('01','23'))]
  def ev(keys):return dict(n=len(keys),correct=sum(s(changed[k][7])==s(changed[k][0])!=0 for k in keys),ties=sum(s(changed[k][7])==0 for k in keys))
  harm=[k for k in prior['correct'] if s(changed[k][7])!=s(changed[k][0])];fix=[k for k in prior['current_wrong'] if s(changed[k][7])==s(changed[k][0])!=0]
  persistent=[k for k in prior['focus_persistent'] if k in fix]
  result=dict(method='corrected_terminal_index_of_sealed_cumulative_offset',source_forecasts=['COLD5.npy','MAIN5.npy'],source_sha=[sha(out/'COLD5.npy'),sha(out/'MAIN5.npy')],folds=folds,rows=row,segments=segments,groups={'all':ev(list(pairs)),'steer':ev(steer),'drive':ev([k for k in pairs if k.endswith(('02','13'))]),'diagonal':ev([k for k in pairs if k.endswith(('03','12'))])},prior_correct_count=len(prior['correct']),prior_correct_loss=harm,new_fixed=fix,persistent_count=len(prior['focus_persistent']),persistent_fixed=persistent,focus=prior['current_wrong'],persistent=prior['focus_persistent'],focus_F0035=[k for k in prior['current_wrong'] if 'F0035' in k],fold_pair_counts={str(j):sum(folds[a]==j and folds[b]==j for a,b in (v[0] for v in pairs.values())) for j in range(5)},metrics={part:err([row[n][part] for n in names]) for part in ('first','continuation','full')},eligibility=dict(all_hard_gates='NOT_EVALUATED',actor_gate='NO-GO',training_authorized=False),failure_original_preserved=True)
  put(out/'CORRECTED_RESULT.json',dict(**BASE,**h,role='RESULT_CORRECTED',status='CORRECTED_RECONCILIATION_ONLY',registration=sha(out/'REGISTRATION.json'),findings=result,physics=0,optimizer_steps=0,policy_queries=0,resource_end=health()))
  put(out/'CLOSEOUT_CORRECTED.json',dict(**BASE,**health(),registration=sha(out/'REGISTRATION.json'),failure_original_preserved=True,wrong_intermediate_preserved=True,correction='index-only on sealed cumulative offsets, no rerun',attempts=dict(COLD5=1,MAIN5=1,INDEPENDENT=1,MAIN_FAILED=1,RESULT_CORRECTED=1)))
  print(json.dumps(dict(status='CORRECTED_RECONCILIATION_ONLY',groups=result['groups'],harm=len(harm),fixed=len(fix),persistent_fixed=len(persistent),F0035=result['focus_F0035']),ensure_ascii=False))
if __name__=='__main__':run()

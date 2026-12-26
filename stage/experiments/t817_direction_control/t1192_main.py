from t1178_control import *
import numpy as np, json, hashlib, math
def sign(x): return int(x>1e-10)-int(x< -1e-10)
def err(v):
 a=np.asarray(v,float); return dict(n=int(a.size),mae=float(np.mean(abs(a))),rmse=float(np.sqrt(np.mean(a*a))),max=float(np.max(abs(a))))
def folds(names):
 return {n:int(hashlib.sha256(('T1192-fold-v1|'+n.split('-B')[0]).encode()).hexdigest(),16)%5 for n in names}
def run():
 out=start('MAIN'); assert load(out/'COLD5.json')['status']=='FORECAST_SEALED'
 arr=np.load(out/'MAIN5.npy',allow_pickle=False); assert arr.shape==(572,400)
 names=sorted(load(out/'MAIN5.json')['findings']); assert len(names)==572 and names==sorted(load(out/'COLD5.json')['findings'])
 f=folds(names); score=load(R/'t1185_wheel_score/MAIN.json')['findings']; pairs=score['pairs']; assert len(pairs)==858
 rows={n:dict(fold=f[n],first=float(arr[i,:100].sum()*80),continuation=float(arr[i,100:].sum()*80),full=float(arr[i,-1]*80)) for i,n in enumerate(names)}
 changed={};segments={}
 for k,v in pairs.items():
  low,high=v[0]; d=rows[high]['full']-rows[low]['full']
  old=list(v[1]); new=list(old); new[7]+=d; new[8]+=d; changed[k]=new
  segments[k]=dict(fold_low=f[low],fold_high=f[high],full=d,old_progress=old[6],new_progress=old[6]+d)
 def s(x): return int(x>1e-10)-int(x< -1e-10)
 steer=[k for k in pairs if k.endswith(('01','23'))]
 groups={}
 for keys,label in [(list(pairs),'all'),(steer,'steer')]:
  groups[label]=dict(n=len(keys),correct=sum(s(changed[k][7])==s(changed[k][0])!=0 for k in keys),ties=sum(s(changed[k][7])==0 for k in keys))
 current=load(R/'t1191_cross_beat_progress/RESULT.json')['groups']; harm=[k for k in current['correct'] if s(changed[k][7])!=s(changed[k][0])]
 finish(out,'MAIN','SCORED_CUDA','read_main=True',labels_read=True,forecast=sha(out/'MAIN5.npy'),
  findings=dict(folds=f,rows=rows,segments=segments,changed=changed,groups=groups,prior_correct_loss=harm,
    previous_wrong=current['current_wrong'],persistent=current['focus_persistent']))
if __name__=='__main__':run()

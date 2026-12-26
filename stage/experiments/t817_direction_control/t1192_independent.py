from t1178_control import *
import numpy as np, json, math, gzip, hashlib
def sign(x): return int(x>1e-10)-int(x< -1e-10)
def err(v):
 a=np.asarray(v,float); return dict(n=int(a.size),mae=float(np.mean(abs(a))),rmse=float(np.sqrt(np.mean(a*a))),max=float(np.max(abs(a))))
def folds(names):
 out={}
 for n in names:
  fam=n.split('-B')[0]
  out[n]=int(hashlib.sha256(('T1192-fold-v1|'+fam).encode()).hexdigest(),16)%5
 return out
def run():
 out=start('INDEPENDENT'); assert not (out/'MAIN_START.json').exists()
 cf=load(out/'COLD5.json'); assert not cf['labels_read']
 corr=np.load(out/'COLD5.npy',allow_pickle=False); assert corr.shape==(572,400)
 names=sorted(cf['findings']); assert len(names)==572
 f=folds(names); assert len(set(f.values()))==5
 # Labels are opened only after forecast snapshot is complete.
 score=load(R/'t1185_wheel_score/INDEPENDENT.json')['findings']
 pairs=score['pairs']; assert len(pairs)==858
 byname={n:i for i,n in enumerate(names)}
 rows={}; segment={}; changed={}
 for i,n in enumerate(names):
  e=corr[i]; rows[n]=dict(fold=f[n],first=80*float(e[:100].sum()),continuation=80*float(e[100:].sum()),full=80*float(e[-1]))
 for k,v in pairs.items():
  low,high=v[0]; dF=rows[high]['first']-rows[low]['first']; dC=rows[high]['continuation']-rows[low]['continuation']; d=dF+dC
  old=list(v[1]); new=list(old); new[7]+=d; new[8]+=d
  segment[k]=dict(fold_low=f[low],fold_high=f[high],first=dF,continuation=dC,full=d,
                  old_progress=old[6],new_progress=old[6]+d,old_q=old[7],new_q=new[7])
  changed[k]=new
 groups={}
 steer=[k for k in pairs if k.endswith(('01','23'))]
 def evaluate(keys,idx=7):
  dif=[changed[k][idx]-changed[k][0] for k in keys]
  return dict(n=len(keys),correct=sum(sign(changed[k][idx])==sign(changed[k][0])!=0 for k in keys),
              ties=sum(sign(changed[k][idx])==0 for k in keys),error=err(dif))
 for keyset,label in [(list(pairs),'all'),(steer,'steer'),
   ([k for k in pairs if k.endswith(('02','13'))],'drive'),
   ([k for k in pairs if k.endswith(('03','12'))],'diagonal')]:
  groups[label]=evaluate(keyset)
 groups['folds']={str(j):evaluate([k for k in steer if f[pairs[k][0][0]]==j and f[pairs[k][0][1]]==j]) for j in range(5)}
 current=load(R/'t1191_cross_beat_progress/RESULT.json')['groups']
 focus=current['focus']; persistent=current['focus_persistent']
 selected=sorted(set(focus)|set(persistent)|{'T1097-F0035-V0-B1029:T1097-F0035-V0-B1030'})
 tracked={k:segment[k] for k in selected if k in segment}
 # compare no-harm among the previously correct 238 turning pairs
 prior_correct=current['correct']; harm=[k for k in prior_correct if sign(changed[k][7])!=sign(changed[k][0])]
 newfix=[k for k in current['current_wrong'] if sign(changed[k][7])==sign(changed[k][0]) and sign(changed[k][0])!=0]
 persistent_fix=[k for k in persistent if sign(changed[k][7])==sign(changed[k][0]) and sign(changed[k][0])!=0]
 metrics={}
 for part,sl in [('first',slice(0,100)),('continuation',slice(100,None)),('full',slice(None))]:
  vals=[]
  for n in names:
   vals.append(float(corr[byname[n],sl].sum()*80))
  metrics[part]=err(vals)
 fold_rows={str(j):dict(n=sum(x==j for x in f.values()),pairs=sum(f[a]==j and f[b]==j for a,b in (v[0] for v in pairs.values()))) for j in range(5)}
 finish(out,'INDEPENDENT','SCORED_CPU',read_main=False,labels_read=True,forecast=sha(out/'COLD5.npy'),
  findings=dict(folds=f,fold_counts=fold_rows,rows=rows,segments=segment,changed=changed,groups=groups,
    tracked=tracked,prior_correct_loss=harm,new_fixes=newfix,persistent_fixed=persistent_fix,
    metrics=metrics,focus=focus,persistent=persistent,labels='T1185 sealed predictions and existing TRAIN pairs only'))
if __name__=='__main__':run()

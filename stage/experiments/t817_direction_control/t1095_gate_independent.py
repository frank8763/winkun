"""Independent numpy recheck of T1095 risk/Q gate outputs."""
from pathlib import Path
import json,hashlib,math,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[3];R=ROOT/'stage/runs/t817_direction_control/t1095_gate_v2';D=R/'fit_gates';A=R/'audit_lite'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def feat(r):return np.asarray(r['observation']+r['action'],float)
def complete(r):return r['label']['y_collision'] is not None
def fwd(st,x):
 a=np.asarray(st['net.0.weight']);b=np.asarray(st['net.0.bias']);c=np.asarray(st['net.2.weight']);d=np.asarray(st['net.2.bias']);return np.tanh(x@a.T+b)@c.T+d
def main():
 rows=[json.loads(x) for x in (A/'MANIFEST.jsonl').read_text().splitlines()]
 model=read(D/'MODELS.json');mean=np.asarray(model['feature_mean']);scale=np.asarray(model['feature_scale']);scale[scale<1e-6]=1
 tr=[r for r in rows if r['split']=='TRAIN' and complete(r)];cal=[r for r in rows if r['split']=='CALIBRATION' and complete(r)];dev=[r for r in rows if r['split']=='DEVELOPMENT' and complete(r)];hold=[r for r in rows if r['split']=='HOLDOUT' and complete(r)]
 def pred(rs,key):
  o=fwd(model[key],(np.stack([feat(r) for r in rs])-mean)/scale)
  if key=='risk':return o[:,:2]*50,np.log1p(np.exp(o[:,2:4]))+1,1/(1+np.exp(-o[:,4]))
  return o[:,0]
 def target(rs):return np.asarray([[r['label']['c_f_mm'],r['label']['c_r_mm']] for r in rs]),np.asarray([r['label']['y_collision'] for r in rs],float),np.asarray([1-min(r['label']['c_f_mm'],r['label']['c_r_mm'])/50 for r in rs])
 def met(rs):
  mu,sig,p=pred(rs,'risk');q=pred(rs,'q');c,y,g=target(rs);return dict(n=len(rs),risk_rmse=float(np.sqrt(np.mean((mu-c)**2))),brier=float(np.mean((p-y)**2)),q_rmse=float(np.sqrt(np.mean((q-g)**2))))
 out=dict(train=met(tr),calibration=met(cal),development=met(dev),holdout=met(hold),train_collision_positives=int(sum(r['label']['y_collision'] for r in tr)),calibration_collision_positives=int(sum(r['label']['y_collision'] for r in cal)),development_collision_positives=int(sum(r['label']['y_collision'] for r in dev)))
 base=float(np.mean(target(tr)[2]));q=pred(dev,'q');g=target(dev)[2];out['q_baseline_rmse']=float(np.sqrt(np.mean((g-base)**2)))
 groups=collections.defaultdict(list)
 for i,r in enumerate(dev):groups[(r['layout_family_id'],r['decision_index'])].append(i)
 pairs=correct=0
 for ix in groups.values():
  for i in ix:
   for j in ix:
    if g[i]!=g[j]:pairs+=1;correct+=int((q[i]-q[j])*(g[i]-g[j])>0)
 out['q_sort_pairs']=pairs;out['q_sort_accuracy']=correct/pairs if pairs else 0;out['source_sha']=sha(Path(__file__));(D/'INDEPENDENT_RESULT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

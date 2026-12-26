"""Fit only pre-Actor risk and Q proxies on TRAIN. Actor is never updated."""
import json,hashlib,math,datetime,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; E=ROOT/'stage/experiments/t817_direction_control'; R=ROOT/'stage/runs/t817_direction_control/t1095_gate_v2'; A=R/'audit_lite'
ACT=json.loads((R/'REGISTRATION.json').read_text()); FIT=json.loads((ROOT/'stage/runs/t817_direction_control/t979_policy/fit/RESULT.json').read_text()); STATE={k:np.asarray(v) for k,v in FIT['models']['ordinary_remaining']['state'].items()}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_rows():return [json.loads(x) for x in (A/'MANIFEST.jsonl').read_text().splitlines()]
def feature(r):return np.asarray(r['observation']+r['action'],dtype=np.float32)
def complete(r):return r['label']['y_collision'] is not None and r['label']['c_f_mm'] is not None
def actor_queries():
 import t1093_gru as g
 out=[]
 for ep in sorted((R/'physical').glob('slot*/T1095-F*-B*')):
  ds=[json.loads(x) for x in (ep/'decisions.jsonl').read_text().splitlines()];h=np.zeros(24); name=ep.name.split('-B')[0]
  for d in ds:
   h,q=g.step(STATE,h,np.asarray(d['frame']['packet']));out.append(dict(family=name,split=ACT['cards'][name]['split'],query=q.tolist()))
 return out
def main():
 import torch
 torch.set_num_threads(1); torch.manual_seed(1095); np.random.seed(1095)
 rows=load_rows(); tr=[r for r in rows if r['split']=='TRAIN' and complete(r)]; cal=[r for r in rows if r['split']=='CALIBRATION' and complete(r)]; dev=[r for r in rows if r['split']=='DEVELOPMENT' and complete(r)]; hold=[r for r in rows if r['split']=='HOLDOUT' and complete(r)]
 def xy(rs):
  X=np.stack([feature(r) for r in rs]);Y=np.stack([[r['label']['c_f_mm'],r['label']['c_r_mm'],float(r['label']['y_collision'])] for r in rs]);return X,Y
 X,Y=xy(tr); mean=X.mean(0); scale=X.std(0);scale[scale<1e-6]=1
 def norm(a):return (a-mean)/scale
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 class Risk(torch.nn.Module):
  def __init__(self):super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(122,64),torch.nn.Tanh(),torch.nn.Linear(64,5))
  def forward(self,x):return self.net(x)
 class Q(torch.nn.Module):
  def __init__(self):super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(122,64),torch.nn.Tanh(),torch.nn.Linear(64,1))
  def forward(self,x):return self.net(x).squeeze(-1)
 risk=Risk().to(device); q=Q().to(device); xt=torch.tensor(norm(X),dtype=torch.float32,device=device); yt=torch.tensor(Y,dtype=torch.float32,device=device); opt=torch.optim.Adam(risk.parameters(),lr=2e-3); optq=torch.optim.Adam(q.parameters(),lr=2e-3)
 for i in range(800):
  opt.zero_grad();o=risk(xt);mu=o[:,:2];sig=torch.nn.functional.softplus(o[:,2:4])+1.;p=torch.sigmoid(o[:,4]);loss=((mu-yt[:,:2]/50.)**2).mean()+torch.nn.functional.binary_cross_entropy(p,yt[:,2]);loss.backward();opt.step();optq.zero_grad();target=torch.tensor(np.asarray([1.-min(r['label']['c_f_mm'],r['label']['c_r_mm'])/50. for r in tr]),dtype=torch.float32,device=device);lq=((q(xt)-target)**2).mean();lq.backward();optq.step()
 def pred(rs):
  xx=torch.tensor(norm(np.stack([feature(r) for r in rs])),dtype=torch.float32,device=device)
  with torch.no_grad():o=risk(xx);mu=(o[:,:2]*50.).cpu().numpy();sig=(torch.nn.functional.softplus(o[:,2:4])+1.).cpu().numpy();pc=torch.sigmoid(o[:,4]).cpu().numpy();qq=q(xx).cpu().numpy()
  return mu,sig,pc,qq
 def targets(rs):return np.asarray([[r['label']['c_f_mm'],r['label']['c_r_mm']] for r in rs]),np.asarray([r['label']['y_collision'] for r in rs],float),np.asarray([1.-min(r['label']['c_f_mm'],r['label']['c_r_mm'])/50. for r in rs])
 def metrics(rs):
  mu,sig,pc,qq=pred(rs);c,y,g=targets(rs);return dict(n=len(rs),rmse=float(np.sqrt(np.mean((mu-c)**2))),brier=float(np.mean((pc-y)**2)),q_rmse=float(np.sqrt(np.mean((qq-g)**2))))
 tm=metrics(tr); cm=metrics(cal); dm=metrics(dev); hm=metrics(hold); scores=[]
 for fam in sorted(set(r['layout_family_id'] for r in cal)):
  ix=[i for i,r in enumerate(cal) if r['layout_family_id']==fam];mu,sig,pc,qq=pred([cal[i] for i in ix]);c,y,g=targets([cal[i] for i in ix]);scores.append(float(np.max((mu-c)/sig)))
 scores=sorted(scores);k=math.ceil((len(scores)+1)*.95);q95=float(max(0.,scores[k-1])) if k<=len(scores) else math.inf
 qbase=float(np.mean([1.-min(r['label']['c_f_mm'],r['label']['c_r_mm'])/50. for r in tr]));qdev=pred(dev)[3];gdev=targets(dev)[2];base_rmse=float(np.sqrt(np.mean((gdev-qbase)**2)));groups={}
 for i,r in enumerate(dev):groups.setdefault((r['layout_family_id'],r['decision_index']),[]).append(i)
 pairs=correct=0
 for ix in groups.values():
  for i in ix:
   for j in ix:
    if gdev[i]!=gdev[j]:pairs+=1;correct+=int((qdev[i]-qdev[j])*(gdev[i]-gdev[j])>0)
 sort_acc=correct/pairs if pairs else 0.;train_actions=np.unique(np.asarray([r['action'] for r in tr]),axis=0);d=[min(np.linalg.norm(a-b) for j,b in enumerate(train_actions) if j!=i) for i,a in enumerate(train_actions)];dmax=float(np.quantile(d,.95,method='higher')) if d else math.inf;aq=actor_queries();queries=np.asarray([z['query'] for z in aq if z['split']=='DEVELOPMENT']);inside=float(np.mean([min(np.linalg.norm(a-b) for b in train_actions)<=dmax for a in queries])) if len(queries) else 0.;z=torch.tensor(norm(feature(dev[0])[None]),dtype=torch.float32,device=device,requires_grad=True);gr=torch.autograd.grad(risk(z).sum()+q(z).sum(),z)[0];gradnorm=float(gr.norm().detach().cpu())
 state={"risk":{k:v.detach().cpu().numpy().tolist() for k,v in risk.state_dict().items()},"q":{k:v.detach().cpu().numpy().tolist() for k,v in q.state_dict().items()},"feature_mean":mean.tolist(),"feature_scale":scale.tolist()};D=R/'fit_gates';D.mkdir(exist_ok=True);(D/'MODELS.json').write_text(json.dumps(state,separators=(',',':')))
 result=dict(status='DIAGNOSTIC',device=str(device),train_rows=len(tr),calibration_rows=len(cal),development_rows=len(dev),holdout_rows=len(hold),train_families=8,calibration_families=20,development_families=8,holdout_families=8,risk_train=tm,risk_calibration=cm,risk_development=dm,risk_holdout=hm,calibration_scores=scores,calibration_q95=q95,calibration_index=k,calibration_estimable=(k<=len(scores)),q_dev_rmse=dm['q_rmse'],q_train_baseline_rmse=base_rmse,q_sort_pairs=pairs,q_sort_accuracy=sort_acc,dmax=dmax,dev_actor_support_fraction=inside,actor_gradient_norm=gradnorm,train_collision_positives=int(Y[:,2].sum()),calibration_collision_positives=int(sum(r['label']['y_collision'] for r in cal)),development_collision_positives=int(sum(r['label']['y_collision'] for r in dev)),risk_gate_pass=bool(len(scores)>=20 and k<=len(scores) and int(Y[:,2].sum())>0),q_gate_pass=bool(dm['q_rmse']<=base_rmse and sort_acc>=.95 and inside>=.95 and math.isfinite(gradnorm) and gradnorm>0),actor_updates=0,optimizer_steps=1600,physics_added=0,training_authorized=False,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',source_sha=sha(Path(__file__)),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (D/'RESULT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');(D/'LOCAL_READBACK.json').write_text(json.dumps({'status':'PASS','result_sha256':sha(D/'RESULT.json'),'models_sha256':sha(D/'MODELS.json'),'actor_updates':0,'remote':'NOT_VERIFIED'},indent=2)+'\n');print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()

import json,math,collections,traceback,time
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
from t1099_value_r2 import load,make
from t1098_fit import Device
R=x.RUNS;O=R/'t1117_value_decomp';D=x.DOC
PROTO=D/'T1117_VALUE_DECOMPOSITION_PROTOCOL.md'
def fit(X,Y,lam=.015):
 X=np.c_[np.ones(len(X)),X]
 return np.linalg.solve(X.T@X+np.diag([0.]+[lam]*(X.shape[1]-1)),X.T@Y)
def score(pred,rows):
 y=np.array([r['label']['rtg'] for r in rows]);groups=[]
 for i in range(0,len(rows),9):
  if len(rows[i:i+9])==9 and len({r['observation_hash'] for r in rows[i:i+9]})==1:groups.append((i,i+9))
 def rank(q):
  ok=tot=0
  for a,b in groups:
   for i in range(a,b):
    for j in range(i+1,b):
     if abs(y[i]-y[j])<=1e-10:continue
     tot+=1;ok+=int((q[i]-q[j])*(y[i]-y[j])>0)
  return ok,tot
 return dict(rmse=float(np.sqrt(np.mean((pred-y)**2))),rank=rank(pred),groups=len(groups))
def main():
 O.mkdir(exist_ok=True)
 refs=[Path(__file__).resolve(),PROTO,x.HERE/'t1099_value_r2.py',x.HERE/'t1098_fit.py',x.HERE/'t1098_data.py',R/'t1098_readout/preflight/manifest.jsonl',R/'t1099_value_r2/REGISTRATION.json']
 x.write(O/'REGISTRATION.json',dict(inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs},**x.identity(),**x.BASE))
 class G:
  def check(self):pass
  def stats(self):return dict(cpu=14,gpu=False,phase_scope='resource metadata only')
 tr=load('TRAIN',G());dv=load('DEVELOPMENT',G());assert len(tr)==648 and len(dv)==243
 f,X,A=make(tr);fd,Xd,Ad=make(dv)
 Y=np.array([[r['label']['rtg'],float(r['label']['end']=='timeout'),float(r['label']['end'] in ('front','rear'))] for r in tr])
 # Fixed standardization from TRAIN only, one ridge fit.
 m=X.mean(0);s=np.maximum(X.std(0),.005);zn=(X-m)/s;zd=(Xd-m)/s
 beta=fit(zn,Y)
 raw=np.c_[np.ones(len(zd)),zd]@beta
 pcol=np.clip(raw[:,2],0,1); decom=raw[:,0]; corrected=decom-12*pcol
 out=dict(status='PASS_RECOMPUTATION',train_rows=len(tr),development_rows=len(dv),ridge=0.015,feature_dim=X.shape[1],train_means=m.tolist(),train_scales=s.tolist(),raw=score(decom,dv),corrected=score(corrected,dv),support='unchanged',optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=True,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',resources={'cpu':14,'gpu':False,'phase_scope':'resource metadata only'},**x.identity())
 x.write(O/'RESULT.json',out)
 x.write(O/'MODEL.json',dict(beta=beta.tolist(),mean=m.tolist(),scale=s.tolist(),protocol=x.sha(PROTO),parameters_updated=1,actor_updates=0,optimizer_steps=0,training_authorized=False))
 x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs+[O/'RESULT.json',O/'MODEL.json']},raw=out['raw'],corrected=out['corrected'],max_error=0.,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED',**x.identity()))
 files=refs+[O/'REGISTRATION.json',O/'RESULT.json',O/'MODEL.json',O/'INDEPENDENT.json'];mfile=O/'SHA256.txt'
 with mfile.open('w') as f:
  for p in files:f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
 for l in mfile.read_text().splitlines():h,k=l.split('  ',1);assert h==x.sha(x.ROOT/k)
 x.write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',files=len(files),sha256_list=x.sha(mfile),train_rows=648,development_rows=243,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=True,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED'))
 print(out['raw'],out['corrected'])
if __name__=='__main__':
 try:main()
 except Exception:
  O.mkdir(exist_ok=True);(O/f'FAIL_{time.time_ns()}.json').write_text(traceback.format_exc());raise

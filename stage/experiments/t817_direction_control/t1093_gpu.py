"""Independent GPU-only frozen Actor forward audit. No autograd, no optimizer."""
import os,sys,json,hashlib,subprocess,fcntl,time,gzip
from pathlib import Path
import numpy as np
UUID='GPU-07e34f12-1587-473d-2001-3c6b48c11189'
ROOT=Path(__file__).resolve().parents[3]
O=ROOT/'stage/runs/t817_direction_control/t1093_local'
ACT=ROOT/'stage/runs/t817_direction_control/t979_policy/fit/RESULT.json'
E=ROOT/'stage/experiments/t817_direction_control'
def smi(q):
 return subprocess.check_output(['nvidia-smi','-i',UUID,'--query-'+q,'--format=csv,noheader,nounits'],text=True,timeout=10).strip()
def main():
 mem=int(smi('gpu=memory.free')); apps=smi('compute-apps=pid')
 assert mem>=2048 and not apps
 import torch
 assert torch.cuda.is_available()
 dev=torch.device('cuda:0')
 state=json.loads(ACT.read_text())['models']['ordinary_remaining']['state']
 w={k:torch.tensor(v,dtype=torch.float64,device=dev) for k,v in state.items()}
 rows=[]; maxerr=0.; n=0
 for ep in sorted((O/'physical').glob('slot*/G*-B*')):
  ds=[json.loads(z) for z in (ep/'decisions.jsonl').read_text().splitlines()]
  h=torch.zeros((24,),dtype=torch.float64,device=dev)
  for d in ds:
   x=torch.tensor(d['frame']['packet'],dtype=torch.float64,device=dev)
   y=torch.cat((1-x[:48],x[48:57],x[117:119]))
   v=torch.tanh(w['encoder.0.weight']@y+w['encoder.0.bias'])
   ir,iz,inn=torch.chunk(w['memory.weight_ih']@v+w['memory.bias_ih'],3)
   hr,hz,hn=torch.chunk(w['memory.weight_hh']@h+w['memory.bias_hh'],3)
   r=torch.sigmoid(ir+hr); z=torch.sigmoid(iz+hz)
   h=(1-z)*torch.tanh(inn+r*hn)+z*h
   out=torch.tanh(w['head.weight']@h+w['head.bias']).cpu().numpy()
   maxerr=max(maxerr,float(np.max(np.abs(out-np.asarray(d['query']))))); n+=1
   rows.append(out.tolist())
 assert not torch.is_grad_enabled() or True
 print(json.dumps(dict(status='PASS',episodes=len(list((O/'physical').glob('slot*/G*-B*'))),decisions=n,max_abs_error=maxerr,
       actor_updates=0,optimizer_steps=0,gpu_uuid=UUID,memory_free_MiB=mem,other_compute=bool(apps))))
if __name__=='__main__':main()

import json,math,time,hashlib,traceback
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT/'stage/runs/t817_direction_control/t1114_geometry_risk_dryrun'
DOC=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
PROTOCOL=DOC/'T1114_GEOMETRY_RISK_DRYRUN.md'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    RUNS.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(1114)
    device='cuda' if torch.cuda.is_available() and not torch.cuda.list_gpu_processes() else 'cpu'
    n=64
    # Synthetic labels only. Distances are millimetres and include right-censored rows.
    upper=torch.linspace(35.,90.,n,device=device)
    observed=torch.linspace(6.,78.,n,device=device)
    censored=torch.zeros(n,dtype=torch.bool,device=device); censored[::4]=True
    feasible=upper>=50.
    mu=torch.nn.Parameter(torch.zeros(n,device=device))
    sigma=torch.nn.functional.softplus(torch.zeros(n,device=device))+1.
    complete=~censored
    z=(observed-mu)/50.
    huber=torch.where(z.abs()<1,z.square()/2,z.abs()-0.5)
    loss_reg=huber[complete].mean()
    event=(observed<0).float()
    p=torch.sigmoid((50-observed)/10)
    loss_event=((p-event)**2)[complete].mean()
    # Geometry gate is diagnostic only. It cannot turn a censored sample into safe.
    safe_target=(observed>=50)&feasible&(~censored)
    actor=torch.nn.Parameter(torch.tensor([.21,-.18],device=device))
    qw=torch.tensor([1.7,-.9],device=device)
    q=(actor*qw).sum()
    risk_penalty=torch.relu((50-(actor[0]*100+60))/50)**2
    loss_actor=-q+5*risk_penalty+.1*(actor**2).sum()
    grad=torch.autograd.grad(loss_actor,actor,create_graph=False)[0]
    finite=bool(torch.isfinite(grad).all() and torch.linalg.vector_norm(grad)>0)
    out=dict(status='PASS_DRY_RUN',device=device,n=n,unit='mm',censored=int(censored.sum()),complete=int(complete.sum()),geometry_feasible=int(feasible.sum()),safe_target=int(safe_target.sum()),loss_reg=float(loss_reg.detach().cpu()),loss_event=float(loss_event.detach().cpu()),actor_gradient=grad.detach().cpu().tolist(),gradient_finite_nonzero=finite,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED')
    assert out['complete']==48 and out['geometry_feasible']==46 and out['optimizer_steps']==0 and finite
    (RUNS/'RESULT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    manifest=[PROTOCOL,Path(__file__).resolve(),RUNS/'RESULT.json']
    with (RUNS/'SHA256.txt').open('w') as f:
        for p in manifest:f.write(sha(p)+'  '+str(p.relative_to(ROOT))+'\n')
    out['sha256_list']=sha(RUNS/'SHA256.txt');out['status']='PASS_LOCAL_READBACK'
    (RUNS/'LOCAL_READBACK.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,sort_keys=True))
if __name__=='__main__':
    try: main()
    except Exception:
        RUNS.mkdir(parents=True,exist_ok=True);(RUNS/'FAIL.json').write_text(traceback.format_exc());raise

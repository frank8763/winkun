from pathlib import Path
import copy,hashlib,importlib.util,json
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun');DOC=ROOT/'stage/docs/day_20261205/t807_cross_seed_forgetting';OUT=ROOT/'stage/runs/t807_cross_seed_forgetting_preflight';CMD=2e-4;HIDDEN=1e-3
spec=importlib.util.spec_from_file_location('t804',ROOT/'stage/experiments/t804_margin_projection/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);R=m.R
ARMS=('U','G','M_cmd','M_state')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rec(logic,p,task):x=m.R.np_load(p);x['task']=task;x['source_sha256']=sha(p);return x
def cmd(logic,a,r):return m.command_tensor(logic,a,r).detach()
def vec(a):return R.L.torch.cat([p.detach().flatten() for p in a.parameters()])
def interp(dst,before,after,alpha):
 with R.L.torch.no_grad():
  for p,b,q in zip(dst.parameters(),before.parameters(),after.parameters(),strict=True):p.copy_(b+alpha*(q-b))
def local(logic,a,b,rs):return max(float((cmd(logic,a,r)-cmd(logic,b,r)).abs().max()) for r in rs)
def state(logic,a,b,r):
 states=R.L.torch.from_numpy(r['states']).float()
 def roll(x):
  h=None;hs=[];cs=[]
  with R.L.torch.no_grad():
   for i in range(len(states)):
    s=states[i].clone()
    if i>0:s[117:119]=cs[-1].float()
    n=x.normalized(s[None]);e,h=x.core(x.encoder(n)[None],h);hs.append(h[0].clone());cs.append(x.location(e[0],n)[0].clamp(-1,1))
  return R.L.torch.stack(hs),R.L.torch.stack(cs)
 ha,ca=roll(a);hb,cb=roll(b);return float((ha-hb).norm(dim=1).max()),float((ca-cb).abs().max())
def project(logic,a,before,base,rs,mode):
 def measure(x):
  l=local(logic,x,before,rs);hs=[];cs=[]
  for r in rs:
   h,c=state(logic,x,before,r);hs.append(h);cs.append(c)
  return l,max(hs),max(cs)
 q=measure(a);viol=q[0]>CMD if mode=='M_cmd' else q[0]>CMD or q[1]>HIDDEN or q[2]>CMD
 if not viol:return 1.,q
 lo,hi=0.,1.
 for _ in range(36):
  mid=(lo+hi)/2;c=copy.deepcopy(before);interp(c,before,a,mid);z=measure(c);ok=z[0]<=CMD and (mode=='M_cmd' or (z[1]<=HIDDEN and z[2]<=CMD))
  if ok:lo=mid
  else:hi=mid
 interp(a,before,a,lo);return lo,measure(a)
def build(logic,seed,arm):
 _,a,v,adam,va=R.chain(logic);base=copy.deepcopy(a);src=m.source_records(logic,seed);idx=(3,4) if seed==0 else (18,19);protect=[rec(logic,ROOT/'stage/runs/t800_multibatch_native_retention'/f'episode_{i:02d}.npz',t) for i,t in zip(idx,('dev_task6_21','hold_task6_06'),strict=True)];rows=[]
 for b in range(10):
  before=copy.deepcopy(a);mode='U' if arm=='U' else 'G';meta=m.update_batch(logic,a,v,adam,va,src,mode,[0.,0.]);alpha=1.;q=(local(logic,a,before,protect),0.,0.)
  if arm in ('M_cmd','M_state'):alpha,q=project(logic,a,before,base,protect,arm)
  rows.append({'batch':b,'projection_alpha':alpha,'local_command_delta':q[0],'hidden_delta':q[1],'closed_loop_command_delta':q[2],'source_command_delta':float((R.L.torch.cat([cmd(logic,a,r) for r in src])-R.L.torch.cat([cmd(logic,base,r) for r in src])).abs().max()),'parameter_delta_l2':float((vec(a)-vec(base)).norm())})
 return a,rows
def main():
 logic=R.B.R.load_logic();out={}
 for seed in (0,1):
  sr={}
  for arm in ARMS:
   a,rows=build(logic,seed,arm);sr[arm]={'policy_sha256':a.phash(),'rows':rows,'nonzero_alpha_batches':sum(x['projection_alpha']>0.05 for x in rows),'final_source_command_delta':rows[-1]['source_command_delta']}
  sr['distinct_hashes']=len({v['policy_sha256'] for a,v in sr.items() if a in ARMS})==4;out[str(seed)]=sr
 passed=all(v['distinct_hashes'] and v['M_state']['nonzero_alpha_batches']>=7 and v['M_state']['final_source_command_delta']>1e-6 for v in out.values())
 result={'state':'PASS_ZERO_PHYSICS_T807' if passed else 'FAIL_ZERO_PHYSICS_T807','native_physics_steps':0,'native_started':False,'seeds':out,'forbidden_tasks_accessed':[]}
 DOC.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
 (DOC/'PREFLIGHT.json').write_text(json.dumps(result,indent=2)+'\n'); (OUT/'PREFLIGHT.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'state':result['state'],'seeds':{s:{'nonzero_alpha':v['M_state']['nonzero_alpha_batches'],'source_delta':v['M_state']['final_source_command_delta']} for s,v in out.items()}}))
if __name__=='__main__':main()

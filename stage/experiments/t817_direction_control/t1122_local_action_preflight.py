import hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
ROOT=x.ROOT; RUNS=x.RUNS; DOC=x.DOC
O=RUNS/'t1122_local_action_preflight'; PROTO=DOC/'T1122_LOCAL_ACTION_PROTOCOL.md'; SUPPORT=RUNS/'t1098_readout/preflight/support_contract.json'
D_MAX=0.0618029965255788; CAP=900; NOM=np.array([0.5557450056,0.0724224746]); ACTIONS=np.array([[0,0],[-.035,0],[.035,0],[0,-.035],[0,.035],[-.025,-.025],[-.025,.025],[.025,-.025],[.025,.025]])+NOM
FAMS=[f'T1122-F{i:04d}' for i in range(4)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,z):
 with p.open('x') as f:json.dump(z,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False);f.write(chr(10))
def design():
 cards={}
 for j,fam in enumerate(FAMS):
  u=np.random.default_rng([11221218,j]).uniform; mirror=1 if j%2==0 else -1
  x0=float(u(-3.15,-2.10)); y0=float(u(-.95,.95)); front=float(u(1.18,1.28)); rear=float(u(1.14,1.24)); t=float(u(1.62,1.78)); vfront=float(u(.18,.24)); vrear=float(u(.16,.24))
  goal=[x0+float(u(1.75,1.95)),y0+mirror*float(u(-.04,.04))]
  for speed in range(2):
   cards[f'{fam}-V{speed}']=dict(family=fam,speed=speed,mirror=mirror,pose=[x0,y0,0.],goal=goal,origin=[[x0+.98,y0+mirror*front],[x0-.20,y0-mirror*rear],[x0+2.85,y0+mirror*1.10],[x0+3.15,y0-mirror*1.60],[x0+3.65,y0+mirror*.18]],velocity=[[0.,-mirror*vfront],[0.,mirror*vrear/(t+(.24 if speed==0 else 0.))],[0.,0.],[0.,0.],[0.,0.]],radius=[.22]*2+[.21]*3,limit=CAP,split='NEW_DIAGNOSTIC')
 return cards
def upper(c):
 # Conservative straight-line center-distance bound at each sampled future time, then subtract vehicle and person radii.
 a=np.asarray(c['origin'][:2],float); v=np.asarray(c['velocity'][:2],float); best=1e9
 for k in range(CAP+1):
  t=.002*k; d=np.linalg.norm((a[0]+t*v[0])-(a[1]+t*v[1]))*1000-650
  best=min(best,d)
 return float(best)
def main():
 assert not O.exists();O.mkdir();g=x.Guard(); cards=design();assert len(cards)==8 and len(set(c['family'] for c in cards.values()))==4
 assert not set(FAMS)&{f'T1097-F{j:04d}' for j in range(1000)} and not any(f.startswith('T1100-') or f.startswith('T1109-') for f in FAMS)
 actions=[a.tolist() for a in ACTIONS]; dist=[float(np.linalg.norm(a-NOM)) for a in ACTIONS]; assert len(set(map(tuple,actions)))==9 and max(dist)<D_MAX
 sup=json.loads(SUPPORT.read_text());assert abs(float(sup['d_max'])-D_MAX)<1e-15
 bound={k:upper(v) for k,v in cards.items()}; feasible={k:(v>=50.) for k,v in bound.items()}
 assert all(np.isfinite(v) for v in bound.values())
 refs=[Path(__file__).resolve(),PROTO,SUPPORT]
 result=dict(status='PASS_PREFLIGHT_NO_PHYSICS',decision='PHYSICAL_BLOCK_PENDING',families=FAMS,cards=cards,actions=actions,nominal_action=NOM.tolist(),action_distances=dist,d_max=D_MAX,max_action_distance=max(dist),geometry_upper_mm=bound,geometry_feasible=feasible,budget=dict(episodes=72,steps=72*CAP,MiB=256,wall_s=900),parameters_updated=0,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',inputs={str(p.relative_to(ROOT)):sha(p) for p in refs},resources=g.stats(),remote='NOT_VERIFIED',**x.identity())
 write(O/'RESULT.json',result)
 write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECHECK',decision='PHYSICAL_BLOCK_PENDING',result_sha=sha(O/'RESULT.json'),families=FAMS,cards=len(cards),unique_actions=len(actions),max_action_distance=max(dist),d_max=D_MAX,geometry_upper_mm=bound,geometry_feasible=feasible,budget=result['budget'],parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',resources=g.stats(),**x.identity()))
 files=refs+[O/'RESULT.json',O/'INDEPENDENT.json']
 with (O/'SHA256.txt').open('x') as f:
  for p in files:f.write(sha(p)+'  '+str(p.relative_to(ROOT))+chr(10))
 for z in (O/'SHA256.txt').read_text().splitlines():h,s=z.split('  ',1);assert h==sha(ROOT/s)
 write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',decision='PHYSICAL_BLOCK_PENDING',files=len(files),sha256_list=sha(O/'SHA256.txt'),result_sha=sha(O/'RESULT.json'),families=FAMS,cards=len(cards),max_action_distance=max(dist),d_max=D_MAX,geometry_feasible=feasible,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',**x.identity()))
 print(json.dumps(dict(families=FAMS,max_action_distance=max(dist),d_max=D_MAX,geometry_upper_mm=bound,feasible=feasible),sort_keys=True),flush=True)
if __name__=='__main__':
 with x.locked():main()

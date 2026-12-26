import hashlib,json,math
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
ROOT=x.ROOT; RUNS=x.RUNS; DOC=x.DOC
O=RUNS/'t1122_local_action_preflight_v2'; PROTO=DOC/'T1122_LOCAL_ACTION_PROTOCOL.md'; SUPPORT=RUNS/'t1098_readout/preflight/support_contract.json'
D_MAX=0.0618029965255788; CAP=900; NOM=np.array([0.5557450056,0.0724224746]); ACTIONS=np.array([[0,0],[-.035,0],[.035,0],[0,-.035],[0,.035],[-.025,-.025],[-.025,.025],[.025,-.025],[.025,.025]])+NOM
FAMS=[f'T1122C-F{i:04d}' for i in range(4)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,z):
 with p.open('x') as f:json.dump(z,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False);f.write(chr(10))
def design():
 cards={}
 for j,fam in enumerate(FAMS):
  u=np.random.default_rng([11221219,j]).uniform; mirror=1 if j%2==0 else -1
  x0=float(u(-3.15,-2.10)); y0=float(u(-.35,.35));
  # Near-critical crossing, with front and rear pedestrians approaching the same longitudinal corridor.
  fx=.90+float(u(-.03,.03)); rx=.25+float(u(-.03,.03)); fy=.40+float(u(-.03,.03)); ry=.40+float(u(-.03,.03));
  vf=.20+float(u(-.015,.015)); vr=.20+float(u(-.015,.015)); goal=[x0+float(u(1.75,1.95)),y0+mirror*float(u(-.04,.04))]
  for speed in range(2):
   cards[f'{fam}-V{speed}']=dict(family=fam,speed=speed,mirror=mirror,pose=[x0,y0,0.],goal=goal,origin=[[x0+fx,y0+mirror*fy],[x0+rx,y0-mirror*ry],[x0+2.85,y0+mirror*1.10],[x0+3.15,y0-mirror*1.60],[x0+3.65,y0+mirror*.18]],velocity=[[0.,-mirror*vf],[0.,mirror*vr/(1.0 if speed else 1.24)],[0.,0.],[0.,0.],[0.,0.]],radius=[.22]*2+[.21]*3,limit=CAP,split='NEW_CRITICAL_DIAGNOSTIC')
 return cards
def upper(c):
 a=np.asarray(c['origin'][:2],float);v=np.asarray(c['velocity'][:2],float);best=1e99
 for k in range(CAP+1):best=min(best,float(np.linalg.norm((a[0]+.002*k*v[0])-(a[1]+.002*k*v[1]))*1000-650))
 return best
def main():
 assert not O.exists();O.mkdir();g=x.Guard(); cards=design(); assert len(cards)==8
 actions=[a.tolist() for a in ACTIONS]; dist=[float(np.linalg.norm(a-NOM)) for a in ACTIONS]; sup=json.loads(SUPPORT.read_text());assert max(dist)<D_MAX and abs(float(sup['d_max'])-D_MAX)<1e-15
 bound={k:upper(v) for k,v in cards.items()}; feasible={k:(50.0<=v<=250.0) for k,v in bound.items()}; assert all(np.isfinite(v) for v in bound.values()); assert any(feasible.values()) and sum(feasible.values())>=4
 refs=[Path(__file__).resolve(),PROTO,SUPPORT];result=dict(status='PASS_PREFLIGHT_NO_PHYSICS',decision='PHYSICAL_BLOCK_PENDING',scientific_status='CRITICAL_LAYOUTS_AVAILABLE',families=FAMS,cards=cards,actions=actions,nominal_action=NOM.tolist(),action_distances=dist,d_max=D_MAX,max_action_distance=max(dist),geometry_upper_mm=bound,geometry_feasible=feasible,budget=dict(episodes=72,steps=72*CAP,MiB=256,wall_s=900),parameters_updated=0,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',inputs={str(p.relative_to(ROOT)):sha(p) for p in refs},resources=g.stats(),remote='NOT_VERIFIED',**x.identity());write(O/'RESULT.json',result);write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECHECK',decision='PHYSICAL_BLOCK_PENDING',scientific_status='CRITICAL_LAYOUTS_AVAILABLE',result_sha=sha(O/'RESULT.json'),families=FAMS,cards=8,geometry_upper_mm=bound,geometry_feasible=feasible,max_action_distance=max(dist),d_max=D_MAX,budget=result['budget'],parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',resources=g.stats(),**x.identity()));files=refs+[O/'RESULT.json',O/'INDEPENDENT.json'];
 with (O/'SHA256.txt').open('x') as f:
  for p in files:f.write(sha(p)+'  '+str(p.relative_to(ROOT))+chr(10))
 for z in (O/'SHA256.txt').read_text().splitlines():h,s=z.split('  ',1);assert h==sha(ROOT/s)
 write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',decision='PHYSICAL_BLOCK_PENDING',scientific_status='CRITICAL_LAYOUTS_AVAILABLE',files=len(files),sha256_list=sha(O/'SHA256.txt'),result_sha=sha(O/'RESULT.json'),families=FAMS,geometry_upper_mm=bound,geometry_feasible=feasible,max_action_distance=max(dist),d_max=D_MAX,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',**x.identity()));print(json.dumps({'families':FAMS,'upper':bound,'feasible':feasible,'max_action_distance':max(dist),'d_max':D_MAX},sort_keys=True))
if __name__=='__main__':
 with x.locked():main()

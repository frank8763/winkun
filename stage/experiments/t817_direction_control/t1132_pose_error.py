"""T1132 GPU readout. Split actual vehicle pose error from geometric residual."""
import fcntl,gzip,json,math,sys,subprocess,time,traceback
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;D=x.DOC;E=x.HERE;T=R/'t1131_clearance';O=R/'t1132_pose_error';REG=O/'REGISTRATION.json'
def rel(p):return str(p.relative_to(x.ROOT))
def retired(z):
 p=Path('/proc',str(z['pid']),'stat');return not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(z['ticks'])
def register(g):
 assert not O.exists() and not list(R.glob('t1132*'))
 assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
 for n in ['RECEIPT.sha256','SHA256.txt']:subprocess.run(['sha256sum','--check','--quiet',str(T/n)],check=True,cwd=x.ROOT)
 tr=x.read(T/'REGISTRATION.json');cases=x.read(T/'CASES.json');res=x.read(T/'RESULT.json');ind=x.read(T/'INDEPENDENT.json')
 assert res['status']=='COMPLETE' and ind['status']=='PASS_RECONSTRUCTION' and len(cases)==192
 assert x.read(T/'LOCAL_READBACK.json')['decision']=='NO-GO'
 files=[T/k for k in ['REGISTRATION.json','RESULT.json','INDEPENDENT.json','CASES.json','GROUPS.json','PAIRS.json','WHEEL_CASES.json','WHEEL_RESULT.json','WHEEL_INDEPENDENT.json']]+[
        D/'T1131_CLEARANCE_REPORT.md',D/'T1131_CLEARANCE_PROTOCOL.md',D/'T1131_WHEEL_NOTE.md',D/'T1132_POSE_ERROR_PROTOCOL.md',
        R/'t1128_factory/ASSEMBLY_CONTRACT.json',R/'t1128_factory/patched.mjb',R.parent/'t444_paired_retention/geometry.mjb.gz']
 for n in ['t1091_r1_exporter','t1098_fit','t1098_data','t1093_gpu','t1131_clearance','t1131_independent','t1131_wheels','t1131_wheels_independent']:files.append(E/(n+'.py'))
 prior={l.split('  ',1)[1]:l[:64] for l in (T/'SHA256.txt').read_text().splitlines()}
 paths={}
 for k,v in tr['paths'].items():
  for suffix in ['ticks.jsonl.gz','decisions.jsonl']:
   p=x.ROOT/v.replace('decisions.jsonl',suffix);paths[k+':'+suffix]=rel(p);files.append(p)
 for p in files:g.check();assert p.is_file()
 O.mkdir();x.write(REG,dict(paths=paths,pins={rel(p):x.sha(p) for p in files},episodes=192,targets=384,max_target_step=900,static_distance=0,physics=0,policy_queries=0,bytes_limit=32*2**20,seconds=210,**x.BASE,**x.identity()))
 print('registered',x.sha(REG))
def angle(q):
 w,u,v,z=q[3:7];return math.atan2(2*(w*z+u*v),1-2*(v*v+z*z))
def load_targets(reg):
 cards=x.read(T/'REGISTRATION.json')['cards'];cases=x.read(T/'CASES.json');out=[]
 for key,path in sorted(reg['paths'].items()):
  if not key.endswith(':ticks.jsonl.gz'):continue
  name,arm=key.split(':');c=cards[name];case=cases[name+':'+arm]
  with gzip.open(x.ROOT/path,'rt') as f:rows=[json.loads(s) for s in f]
  dlines=(x.ROOT/reg['paths'][name+':decisions.jsonl']).read_text().splitlines()
  q500=json.loads(dlines[5])['frame']['qpos'];q600=json.loads(dlines[6])['frame']['qpos']
  for j in (0,1):
   first=case['first'][j];pred=case['prediction'][j];alarm=pred['alarm']
   if first is not None and first<=900:target=first;kind='event'
   elif alarm is not None and alarm<=900:target=alarm;kind='alarm'
   elif len(rows)>=900:target=900;kind='horizon'
   else:continue
   exact=case['snap'].get(str(first),[])[j]['distance'] if first is not None and first<=900 else None
   out.append(dict(key=name+':'+arm,person=j,target=target,kind=kind,first=first,alarm=alarm,steps=len(rows),q500=q500,q600=q600,q=rows[target-1]['qpos'],card=c,case=case,exact=exact))
 return out
def rect(t,pos,person,center,half):
 x0,y0,yaw=pos;dx=person[:,0]-x0;dy=person[:,1]-y0
 u=t.cos(yaw)*dx+t.sin(yaw)*dy;v=-t.sin(yaw)*dx+t.cos(yaw)*dy
 a=t.abs(u-center[0])-half[0];b=t.abs(v-center[1])-half[1]
 return t.sqrt(t.clamp(a,min=0)**2+t.clamp(b,min=0)**2)+t.minimum(t.maximum(a,b),t.tensor(0.,device=dev.dev))
def calc(dev,targets):
 t=dev.t;N=len(targets)
 q500=dev.tensor([z['q500'] for z in targets]);q600=dev.tensor([z['q600'] for z in targets]);qa=dev.tensor([z['q'] for z in targets]);ts=dev.tensor([z['target'] for z in targets],dtype=t.float64)
 def pose(q):return t.stack((q[:,0],q[:,1],t.atan2(2*(q[:,3]*q[:,6]+q[:,4]*q[:,5]),1-2*(q[:,5]**2+q[:,6]**2))),1)
 p5=pose(q500);p6=pose(q600);pa=pose(qa);pp=p6+(ts-600.)[:,None]/100.*(p6-p5)
 person=dev.tensor([np.asarray(z['card']['origin'][z['person']][:2])+np.asarray(z['card']['velocity'][z['person']][:2])*(z['target']/500.) for z in targets])
 def dpose(p):
  b=rect(t,p,person,(0.,0.),(.43,.27));w1=rect(t,p,person,(-.30,.27),(.12,.035));w2=rect(t,p,person,(-.30,-.27),(.12,.035))
  return t.minimum(b,t.minimum(w1,w2)),b
 base,b0=dpose(pp);act,a0=dpose(pa);contrib=t.zeros((N,3),dtype=t.float64,device=dev.dev)
 import itertools
 for perm in itertools.permutations(range(3)):
  cur=pp.clone();val=dpose(cur)[0]
  for idx in perm:
   cur=cur.clone();cur[:,idx]=pa[:,idx];new=dpose(cur)[0];contrib[:,idx]+=new-val;val=new
 contrib/=6.
 full=dev.tensor([z['exact'] if z['exact'] is not None else float('nan') for z in targets])
 return dict(pred=base.cpu().numpy(),actual=act.cpu().numpy(),body_pred=b0.cpu().numpy(),body_actual=a0.cpu().numpy(),contrib=contrib.cpu().numpy(),geom=(full-act).cpu().numpy(),full=full.cpu().numpy(),pose_pred=pp.cpu().numpy(),pose_actual=pa.cpu().numpy())
def work(g,stack):
 reg=x.read(REG);assert retired(reg)
 for k,h in reg['pins'].items():g.check();assert x.sha(x.ROOT/k)==h,k
 x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**x.BASE))
 from t1098_fit import Device
 global dev
 dev=Device(g);stack.enter_context(dev.t.inference_mode());targets=load_targets(reg);assert len(targets)==384
 out=calc(dev,targets);rows=[]
 for i,z in enumerate(targets):
  a=z['case']['prediction'][z['person']]
  rows.append(dict(key=z['key'],person=z['person'],target=z['target'],kind=z['kind'],first=z['first'],alarm=z['alarm'],label=a['label'],predicted=float(out['pred'][i]),actual=float(out['actual'][i]),body_pred=float(out['body_pred'][i]),body_actual=float(out['body_actual'][i]),contrib=[float(v) for v in out['contrib'][i]],geom=None if z['exact'] is None else float(out['geom'][i]),full=None if z['exact'] is None else float(out['full'][i]),nearest=None if z['exact'] is None else z['case']['snap'][str(z['first'])][z['person']]['kind']))
 x.write(O/'CASES.json',dict(rows=rows))
 from collections import Counter
 summary={}
 for role in ['all','rear_fn','rear_event','rear_negative']:
  sub=[r for r in rows if role=='all' or (role=='rear_fn' and r['person']==1 and r['label']=='FN') or (role=='rear_event' and r['person']==1 and r['kind']=='event') or (role=='rear_negative' and r['person']==1 and r['kind']!='event')]
  summary[role]=dict(n=len(sub),kinds=dict(Counter(r['kind'] for r in sub)),median_pred=float(np.median([r['predicted'] for r in sub])),median_actual=float(np.median([r['actual'] for r in sub])),median_contrib=np.median(np.array([r['contrib'] for r in sub]),axis=0).tolist(),range_contrib=[float(np.min([r['contrib'][j] for r in sub])) for j in range(3)]+[float(np.max([r['contrib'][j] for r in sub])) for j in range(3)],median_geom=float(np.nanmedian([r['geom'] for r in sub])) if any(r['geom'] is not None for r in sub) else None)
 x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),sha={'CASES':x.sha(O/'CASES.json')},rows=len(rows),physics=0,policy_queries=0,actor_gate='NO-GO',resources=dev.summary(),**x.BASE,**x.identity()))
if __name__=='__main__':
 import contextlib
 with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd,contextlib.ExitStack() as stack:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   if sys.argv[1]=='register':register(x.Guard())
   else:assert sys.argv[1]=='read' and not (O/'START.json').exists();work(x.Guard(),stack)
  except BaseException:
   x.write((O if O.exists() else D)/f'T1132_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE));raise

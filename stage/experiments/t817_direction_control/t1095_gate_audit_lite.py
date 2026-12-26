"""Independent JSONL audit for T1095. No producer labels, simulator calls or updates."""
from pathlib import Path
import json,hashlib,math,collections,datetime,gzip
import numpy as np
import t1091_r1_cold as cold
import t1093_gru as gru
ROOT=Path(__file__).resolve().parents[3]
E=ROOT/'stage/experiments/t817_direction_control'
R=ROOT/'stage/runs/t817_direction_control/t1095_gate_v2'
ACT=R/'REGISTRATION.json'; FIT=ROOT/'stage/runs/t817_direction_control/t979_policy/fit/RESULT.json'
STATE={k:np.asarray(v) for k,v in json.loads(FIT.read_text())['models']['ordinary_remaining']['state'].items()}
def h(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 reg=json.loads(ACT.read_text()); bounds=cold.check_units(json.loads((R/'FIELD_UNIT_MAP.json').read_text()))
 rows=[]; episodes=steps=decisions=0; max_actor=max_time=0.; counts=collections.Counter(); fam=collections.Counter(); unique=set()
 for ep in sorted((R/'physical').glob('slot*/T1095-F*-B*')):
  done=json.loads((ep/'DONE.json').read_text()); ds=[json.loads(x) for x in (ep/'decisions.jsonl').read_text().splitlines()]
  with gzip.open(ep/'ticks.jsonl.gz','rt') as g:ticks=[json.loads(x) for x in g]
  name=done['name']; b=int(done['b']); episodes+=1; steps+=len(ticks); decisions+=len(ds); fam[name]+=1
  assert name in reg['cards'] and done['actor_sha']==reg['actor_sha'] and done['steps']==len(ticks) and 500<len(ticks)<=900 and len(ds)==math.ceil(len(ticks)/100)
  hidden=np.zeros(24)
  for k,d in enumerate(ds):
   f=d['frame']; assert d['k']==k and f['step']==100*k and len(f['packet'])==120
   arr=np.asarray(f['packet'],float); assert np.all(arr>=bounds[0]) and np.all(arr<=bounds[1])
   hidden,out=gru.step(STATE,hidden,arr); err=float(np.max(np.abs(out-np.asarray(d['query'])))); max_actor=max(max_actor,err); assert err<5e-7
   assert abs(float(f['time'])-0.002*f['step'])<1e-10
   if k>=5:
    meta=done['rows'][k-5]; r=meta['r1']; assert meta['step']==100*k and meta['time']==f['time'] and r['y_collision'] in (0,1,None)
    if r['y_collision'] is not None: assert r['censoring_reason']=='none'
    else: assert r['censoring_reason']!='none'
    row=dict(layout_family_id=name,mirror_id=reg['cards'][name]['mirror'],speed_variant_id=reg['cards'][name]['speed'],start_id=name+'-start',episode_id=f'{name}-B{b}',decision_index=k,decision_time_s=f['time'],observation=f['packet'],action=d['command']['a'],label=r,split=reg['cards'][name]['split'],feature_version='raw120-v1')
    row['observation_hash']=h(row['observation']); row['action_hash']=h(row['action']); row['label_hash']=h(row['label']); row['row_hash']=h(row); unique.add(row['row_hash']); rows.append(row)
  last=0.
  for i,z in enumerate(ticks,1):
   assert z['step']==i and z['time']>last and abs(z['time']-.002*i)<1e-10; last=z['time']; max_time=max(max_time,abs(z['time']-.002*i)); assert z['status'] in ('running','collision','timeout','arrival','offroad')
  counts[(reg['cards'][name]['split'],done['status'])]+=1
 split=collections.Counter(reg['cards'][n]['split'] for n in fam)
 assert len(fam)==44 and all(v==9 for v in fam.values()) and len(unique)==len(rows)
 result=dict(status='PASS',episodes=episodes,physical_steps=steps,decisions=decisions,rows=len(rows),unique_rows=len(unique),families=len(fam),split_counts=dict(split),status_counts={str(k):v for k,v in counts.items()},actor_max_abs_error=max_actor,time_max_abs_error=max_time,actor_updates=0,optimizer_steps=0,physics_added=0,training_authorized=False,source_sha=sha(Path(__file__)),remote='NOT_VERIFIED',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 D=R/'audit_lite';D.mkdir(exist_ok=True);(D/'RESULT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');(D/'MANIFEST.jsonl').write_text('\n'.join(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':')) for r in rows)+'\n');(D/'LOCAL_READBACK.json').write_text(json.dumps({'status':'PASS','result_sha256':sha(D/'RESULT.json'),'manifest_sha256':sha(D/'MANIFEST.jsonl'),'remote':'NOT_VERIFIED'},indent=2)+'\n'); print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()

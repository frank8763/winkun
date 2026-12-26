import json,gzip,collections,math
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
S=x.RUNS/'t1105_release';O=x.RUNS/'t1105_release'/'score'
def outcome(t):
 return 'front' if 'real_circle_obs_0' in t[-1]['contact'] else 'rear' if 'real_circle_obs_1' in t[-1]['contact'] else 'timeout'
def run():
 O.mkdir(exist_ok=True)
 reg=x.read(S/'REGISTRATION.json');rows={}
 for ep in sorted(S.glob('physical/slot*/T1100*-B*')):
  with gzip.open(ep/'ticks.jsonl.gz','rt') as f:t=list(map(json.loads,f))
  b=int(ep.name.rsplit('-B',1)[1]);o=outcome(t);g=np.array([z['gap'] for z in t])
  rows[ep.name]=dict(name=ep.name.rsplit('-B',1)[0],b=b,outcome=o,steps=len(t),min_mm=(g.min(0)*1000).tolist(),safe=bool(o=='timeout' and g.min()>=.05),clear=bool(o=='timeout' and g[-1,0]>g[-51,0] and g[-1,1]>g[-51,1]),first=int(np.argmin(g.min(1))+1))
 names=sorted({r['name'] for r in rows.values()}); stats={}
 basecases=x.read(x.RUNS/'t1103d_coordination_contrast/CASES.json');
 for n in names: rows[f'{n}-B0']=basecases[f'{n}-B0']
 for b in range(0,9):
  if b==0: continue
  q=[rows[f'{n}-B{b}'] for n in names];stats[b]=dict(n=48,outcomes=dict(collections.Counter(r['outcome'] for r in q)),safe=sum(r['safe'] for r in q),clear=sum(r['clear'] for r in q),after900=sum(r['steps']>900 and r['outcome']!='timeout' for r in q),median_min=np.median([min(r['min_mm']) for r in q]).tolist())
 z={}
 for b in range(1,9):
  q=[rows[f'{n}-B{b}'] for n in names];base=[rows[f'{n}-B0'] for n in names]
  z[b]=dict(saved=sum(a['outcome']=='rear' and r['outcome']=='timeout' for a,r in zip(base,q)),new_front=sum(a['outcome']=='timeout' and r['outcome']=='front' for a,r in zip(base,q)),safe_gain=sum(not a['safe'] and r['safe'] for a,r in zip(base,q)),safe_loss=sum(a['safe'] and not r['safe'] for a,r in zip(base,q)),same_rear=sum(a['outcome']==r['outcome']=='rear' for a,r in zip(base,q)))
 x.write(O/'RESULT.json',dict(arms=stats,vs_b0=z,rows=rows,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',**x.BASE))
if __name__=='__main__':
 with x.locked():run()

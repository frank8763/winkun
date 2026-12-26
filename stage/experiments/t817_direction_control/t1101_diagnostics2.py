import json,math,collections
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1101_contrast';S=x.RUNS/'t1100_timing'
def main():
 cases=x.read(O/'CASES.json');names=sorted({k.rsplit('-B',1)[0] for k in cases})
 out={}
 for b in range(15):
  q=[cases[f'{n}-B{b}'] for n in names]
  out[str(b)]={'n':48,'outcomes':dict(collections.Counter(r['outcome'] for r in q)),
   'safe':sum(r['safe'] for r in q),'clear':sum(r['clear'] for r in q),
   'after900_collision':sum(r['steps']>900 and r['outcome']!='timeout' for r in q),
   'min_mm_quantiles':np.quantile([min(r['min_mm']) for r in q],[0,.5,1]).tolist()}
 z=x.read(O/'RESULT.json')
 d={'support':{'actions':'T1100 fixed actions are descriptive only','new_visible_at_early':sum(x.read(O/'CASES.json')[f'{n}-B1']['feature'][15]>0 for n in names),
 'new_visible_at_late':sum(x.read(O/'CASES.json')[f'{n}-B5']['feature'][15]>0 for n in names)},
 'arms':out,'timing':z['timing'],'duration':z['duration'],'cross':z['cross'],
 'actor_updates':0,'closed_loop_benefit':'NOT_MEASURED','decision':'NO-GO'}
 x.write(O/'DIAGNOSTICS.json',d)
if __name__=='__main__':
 with x.locked():main()

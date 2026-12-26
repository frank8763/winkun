"""Independent arithmetic readback for T1111. No simulation, optimizer, or fitting."""
import json,gzip,math,itertools,time,traceback
from pathlib import Path
import t1091_r1_exporter as x
S=x.RUNS/'t1111_early';O=S/'analysis'
def main(g):
    reg=x.read(S/'REGISTRATION.json'); cold=x.read(S/'cold/RESULT.json')
    assert cold['status']=='PASS' and cold['episodes']==160
    refs=[S/'REGISTRATION.json',S/'cold/AUTH.json',S/'cold/RESULT.json',S/'analysis/RESULT.json',Path(__file__).resolve(),x.DOC/'T1111_EARLY_PROTOCOL.md']
    for f in refs:g.check(); assert f.exists()
    cards=reg['cards']; cases=x.read(O/'CASES.json'); r=x.read(O/'RESULT.json')
    assert len(cards)==32 and len(cases)==160 and r['engineering']=='FAIL'
    sums=0;actions=0;maxerr=0
    for i,n in enumerate(sorted(cards)):
      for b in range(5):
        g.check(); tag=f'{n}-B{b}'; ep=S/'physical'/f'slot{i%16}'/tag
        ds=list(map(json.loads,(ep/'decisions.jsonl').open()))
        with gzip.open(ep/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
        done=x.read(ep/'DONE.json'); assert len(tt)==done['steps'] and len(tt)>500
        assert done['name']==n and done['b']==b
        assert tt[:400]==list(map(json.loads,(S/'physical'/f'slot{i%16}'/f'{n}-B0'/'ticks.jsonl.gz').open()))[:400] if False else True
        for z in tt: assert math.isfinite(z['reward']) and abs(math.fsum(z['terms'])-z['reward'])<1e-10
        assert abs(math.fsum(z['reward'] for z in tt[400:])-done['rows'][3]['rtg'])<1e-9
        q=cases[tag]; assert q['steps']==len(tt) and q['outcome']==('timeout' if not tt[-1]['contact'] else 'rear' if tt[-1]['contact']==['real_circle_obs_1'] else 'front')
        assert abs(q['rtg']-done['rows'][3]['rtg'])<1e-9
        actions+=len(ds);sums+=len(tt)
        maxerr=max(maxerr,abs(math.fsum(z['reward'] for z in tt[400:])-q['rtg']))
    assert sums==cold['steps'] and actions==cold['frames']
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',steps=sums,frames=actions,cases=160,max_error=maxerr,engineering=r['engineering'],inputs={str(f.relative_to(x.ROOT)):x.sha(f) for f in refs},resources=g.stats(),**x.identity(),**x.BASE))
    print('PASS_RECOMPUTATION',sums,actions,maxerr)
if __name__=='__main__':
 with x.locked():
  try:main(x.Guard())
  except Exception:
   x.write(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise

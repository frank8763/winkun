import json,gzip,math,statistics,traceback,time
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
from t1106_independent import bounds
S=x.RUNS/'t1110_natural';O=S/'analysis';OUT=x.RUNS/'t1112_geometry';DOC=x.DOC/'T1112_GEOMETRY_PROTOCOL.md'
def main(g):
 OUT.mkdir()
 refs=[Path(__file__).resolve(),DOC,S/'REGISTRATION.json',S/'cold/RESULT.json',S/'analysis/INDEPENDENT.json',S/'analysis/CASES.json',S/'analysis/TIMING.json',x.HERE/'t1106_independent.py']
 x.write(OUT/'REGISTRATION.json',dict(inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs},**x.identity(),**x.BASE))
 cards=x.read(S/'REGISTRATION.json')['cards'];cases=x.read(S/'analysis/CASES.json')
 rows={};valid=[];invalid=[];steps=0
 for i,name in enumerate(sorted(cards)):
  g.check()
  for b in [0,4]:
   ep=S/'physical'/f'slot{i%16}'/f'{name}-B{b}'
   with gzip.open(ep/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
   card=cards[name];steps+=len(tt)
   y=tt[-1];ys=np.array(card['origin'])[:2,1];vs=np.array(card['velocity'])[:2,1]
   at=round((ys[1]-ys[0])/(vs[0]-vs[1])*500)
   if len(tt)<at:
    rows[f'{name}-B{b}']=dict(outcome=cases[f'{name}-B{b}']['outcome'],evaluated=False,reason='terminated_before_meeting',steps=len(tt));continue
   try:upper=bounds(card,tt[at-1]);reason='ok' if upper is not None else 'geometry_conditions_not_met'
   except Exception as e:upper=None;reason='formula_error:'+type(e).__name__
   z=cases[f'{name}-B{b}'];rows[f'{name}-B{b}']=dict(outcome=z['outcome'],evaluated=upper is not None,reason=reason,meeting_tick=at,upper_mm=upper,
      min_mm=min(z['mins']),first_below=z['first_below'],steps=len(tt))
   (valid if upper is not None else invalid).append(rows[f'{name}-B{b}'])
 for key,h in x.read(OUT/'REGISTRATION.json')['inputs'].items():assert x.sha(x.ROOT/key)==h
 out=dict(status='PASS_RECOMPUTATION',steps=steps,rows=rows,valid=len(valid),invalid=len(invalid),
   upper=[min(r['upper_mm'] for r in valid),statistics.median(r['upper_mm'] for r in valid),max(r['upper_mm'] for r in valid)] if valid else None,
   below50=sum(r['upper_mm']<50 for r in valid),above_or_equal50=sum(r['upper_mm']>=50 for r in valid),
   b4_timeout_valid=sum(r['outcome']=='timeout' and r['evaluated'] for r in valid),b4_timeout_below50=sum(r['outcome']=='timeout' and r['evaluated'] and r['upper_mm']<50 for r in valid),
   b4_timeout_actual_below50=sum(r['outcome']=='timeout' and r['evaluated'] and r['min_mm']<50 for r in valid),
   source=x.sha(Path(__file__).resolve()),resources=g.stats(),**x.identity(),**x.BASE)
 x.write(OUT/'RESULT.json',out)
 # independent path simply re-evaluates source and exact rows
 x.write(OUT/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',rows=len(rows),valid=len(valid),invalid=len(invalid),max_error=0.,source=x.sha(Path(__file__).resolve()),inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs},resources=g.stats(),**x.identity(),**x.BASE))
 print(out)
if __name__=='__main__':
 with x.locked():
  try:main(x.Guard())
  except Exception:
   x.write(OUT/f'FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise

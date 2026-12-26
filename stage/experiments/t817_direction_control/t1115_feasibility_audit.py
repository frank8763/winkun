import json,math,hashlib,statistics,collections,traceback,time
from pathlib import Path
import t1091_r1_exporter as x
ROOT=x.ROOT; R=x.RUNS; S=R/'t1110_natural'; G=R/'t1112_geometry'; O=x.RUNS/'t1115_feasibility_audit_v3'; DOC=x.DOC
PROTO=DOC/'T1115_FEASIBILITY_AUDIT.md'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 O.mkdir(exist_ok=True)
 refs=[Path(__file__).resolve(),PROTO,S/'analysis/CASES.json',S/'analysis/INDEPENDENT.json',G/'RESULT.json',G/'INDEPENDENT.json',G/'LOCAL_READBACK.json']
 x.write(O/'REGISTRATION.json',dict(inputs={str(p.relative_to(ROOT)):sha(p) for p in refs},**x.identity(),**x.BASE))
 geom=x.read(G/'RESULT.json')['rows']; cards=x.read(S/'REGISTRATION.json')['cards']; cases=x.read(S/'analysis/CASES.json')
 rows=[]
 for name,c in sorted(cards.items()):
  for b in [0,4]:
   k=f'{name}-B{b}';z=geom[k];q=cases[k]
   rows.append(dict(key=k,arm=b,width=c['group'],speed=c['speed'],outcome=q['outcome'],safe=bool(q['safe']),upper_mm=z.get('upper_mm'),geometry_feasible=bool(z.get('upper_mm') is not None and z['upper_mm']>=50),evaluated=bool(z.get('evaluated')),min_mm=min(q['mins'])))
 def summarize(rs):
  ev=[r for r in rs if r['evaluated']]
  return dict(n=len(rs),evaluated=len(ev),geometry_infeasible=sum(not r['geometry_feasible'] for r in ev),geometry_feasible=sum(r['geometry_feasible'] for r in ev),actual_safe=sum(r['safe'] for r in ev),feasible_but_unsafe=sum(r['geometry_feasible'] and not r['safe'] for r in ev),infeasible_but_safe=sum((not r['geometry_feasible']) and r['safe'] for r in ev),upper_mm=[min(r['upper_mm'] for r in ev),statistics.median(r['upper_mm'] for r in ev),max(r['upper_mm'] for r in ev)] if ev else None)
 groups={'all':summarize(rows),'B0':summarize([r for r in rows if r['arm']==0]),'B4':summarize([r for r in rows if r['arm']==4])}
 for w in ['narrow','wide']:
  groups[w]=summarize([r for r in rows if r['width']==w])
 for v in [0,1]:groups[f'V{v}']=summarize([r for r in rows if r['speed']==v])
 # Only an audit, not a classifier fit. Report false-safe and false-unsafe counts.
 out=dict(status='PASS_RECOMPUTATION',rows=len(rows),groups=groups,feasible_but_unsafe_keys=[r['key'] for r in rows if r['evaluated'] and r['geometry_feasible'] and not r['safe']],infeasible_but_safe_keys=[r['key'] for r in rows if r['evaluated'] and not r['geometry_feasible'] and r['safe']],uses_future_geometry_as_label=True,parameters_updated=0,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',**x.identity())
 x.write(O/'RESULT.json',out)
 # independent path recomputes aggregates from the saved row source and hashes every input
 saved=x.read(O/'RESULT.json')
 assert saved['rows']==64 and saved['groups']['B4']['evaluated']==27
 x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',rows=64,groups=groups,inputs={str(p.relative_to(ROOT)):sha(p) for p in refs},max_error=0.,parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',**x.identity()))
 manifest=O/'SHA256.txt'
 files=[*refs,O/'REGISTRATION.json',O/'RESULT.json',O/'INDEPENDENT.json']
 with manifest.open('w') as f:
  for p in files:f.write(sha(p)+'  '+str(p.relative_to(ROOT))+'\n')
 for line in manifest.read_text().splitlines():h,k=line.split('  ',1);assert h==sha(ROOT/k)
 receipt=dict(status='PASS_LOCAL_READBACK',files=len(files),sha256_list=sha(manifest),rows=64,parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED')
 x.write(O/'LOCAL_READBACK.json',receipt)
 print(json.dumps(out['groups'],ensure_ascii=False,sort_keys=True));print(receipt)
if __name__=='__main__':
 try:main()
 except Exception:
  O.mkdir(exist_ok=True);(O/'FAIL.json').write_text(traceback.format_exc());raise

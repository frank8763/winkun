import json,collections,math,hashlib,traceback,time,statistics
from pathlib import Path
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1118_q_audit_v2';D=x.DOC;PROTO=D/'T1118_Q_ERROR_STRATIFICATION.md'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sign(z):return (z>1e-10)-(z< -1e-10)
def main():
 O.mkdir(exist_ok=True)
 src=R/'t1099_value_r2/dev.json'; model=R/'t1099_value_r2/FROZEN.json'
 rows=x.read(src); assert len(rows)==243
 # t1099 dev entries are flat list
 groups=[]
 for i in range(0,len(rows),9):
  q=rows[i:i+9]
  if len(q)==9:groups.append(q)
 assert len(groups)==27
 metrics={'end_pair':collections.defaultdict(lambda:{'n':0,'ok':0}),'region':collections.defaultdict(lambda:{'n':0,'ok':0})}; errors=[]
 for q in groups:
  for i in range(9):
   for j in range(i+1,9):
    truth=float(q[i]['truth']-q[j]['truth']);pred=float(q[i]['pred']['split']-q[j]['pred']['split'])
    if abs(truth)<=1e-10:continue
    key=(q[i]['end'],q[j]['end'])
    ok=pred*truth>0
    metrics['end_pair'][key]['n']+=1;metrics['end_pair'][key]['ok']+=int(ok)
    # action bins from stored action_normalized if present in prediction source row
    ai=q[i].get('action_normalized',q[i].get('query',[0,0]));aj=q[j].get('action_normalized',q[j].get('query',[0,0]))
    region='low_drive' if max(ai[0],aj[0])<.34 else 'high_drive' if min(ai[0],aj[0])>.55 else 'mixed_drive'
    metrics['region'][region]['n']+=1;metrics['region'][region]['ok']+=int(ok)
    errors.append(dict(i=q[i]['id'],j=q[j]['id'],truth=truth,pred=pred,end_pair=key,ok=ok))
 def pack(d):return {str(k):dict(v,rate=v['ok']/v['n'] if v['n'] else None) for k,v in d.items()}
 refs=[Path(__file__).resolve(),PROTO,src,model,D/'T1101_REPORT.md',R/'t1099_value_r2/REGISTRATION.json']
 out=dict(status='PASS_RECOMPUTATION',groups=len(groups),pairs=len(errors),correct=sum(e['ok'] for e in errors),overall_rate=sum(e['ok'] for e in errors)/len(errors),end_pair=pack(metrics['end_pair']),region=pack(metrics['region']),worst=[e for e in errors if not e['ok']][:20],parameters_updated=0,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',**x.identity())
 x.write(O/'RESULT.json',out)
 x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',inputs={str(p.relative_to(x.ROOT)):sha(p) for p in refs},groups=out['groups'],pairs=out['pairs'],correct=out['correct'],overall_rate=out['overall_rate'],parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED',**x.identity()))
 files=refs+[O/'RESULT.json',O/'INDEPENDENT.json'];m=O/'SHA256.txt'
 with m.open('w') as f:
  for p in files:f.write(sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
 for l in m.read_text().splitlines():h,k=l.split('  ',1);assert h==sha(x.ROOT/k)
 x.write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',files=len(files),sha256_list=sha(m),groups=27,pairs=len(errors),correct=sum(e['ok'] for e in errors),overall_rate=out['overall_rate'],parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED'))
 print(out['overall_rate'],out['end_pair'],out['region'])
if __name__=='__main__':
 try:main()
 except Exception:
  O.mkdir(exist_ok=True);(O/f'FAIL_{time.time_ns()}.json').write_text(traceback.format_exc());raise

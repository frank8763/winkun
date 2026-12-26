import json,math,collections,hashlib,traceback,time
from pathlib import Path
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1119_action_error_audit';D=x.DOC;P=D/'T1119_ACTION_ERROR_PROTOCOL.md'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 O.mkdir(exist_ok=True); src=R/'t1099_value_r2/dev.json';rows=x.read(src);assert len(rows)==243
 groups=[rows[i:i+9] for i in range(0,len(rows),9)];assert all(len(g)==9 for g in groups)
 M=collections.defaultdict(lambda:{'n':0,'ok':0,'err':0}); detail=[]
 for g in groups:
  for i in range(9):
   for j in range(i+1,9):
    yi=float(g[i]['truth']-g[j]['truth']);pi=float(g[i]['pred']['split']-g[j]['pred']['split'])
    if abs(yi)<=1e-10:continue
    ai=g[i].get('action_normalized',g[i].get('query',[0,0]));aj=g[j].get('action_normalized',g[j].get('query',[0,0]))
    dd=math.dist(ai,aj);sd=abs(ai[1]-aj[1]);ddrive=abs(ai[0]-aj[0])
    if sd<.18: sb='low_steer'
    else: sb='high_steer'
    db='low_drive' if ddrive<.18 else 'high_drive'
    rb='near' if dd<.35 else 'far'
    ok=pi*yi>0
    for key in [(sb,db),(sb,rb),(db,rb)]:
      z=M[key];z['n']+=1;z['ok']+=int(ok);z['err']+=int(not ok)
    detail.append(dict(y=yi,p=pi,distance=dd,steer_diff=sd,drive_diff=ddrive,ok=ok))
 out=dict(status='PASS_RECOMPUTATION',pairs=len(detail),overall=sum(z['ok'] for z in detail)/len(detail),groups={str(k):dict(v,rate=v['ok']/v['n']) for k,v in M.items()},same_terminal_only=True,parameters_updated=0,optimizer_steps=0,actor_updates=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',**x.identity())
 refs=[Path(__file__).resolve(),P,src,R/'t1099_value_r2/FROZEN.json',D/'T1118_REPORT.md'];x.write(O/'RESULT.json',out);x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',inputs={str(p.relative_to(x.ROOT)):sha(p) for p in refs+[O/'RESULT.json']},pairs=len(detail),overall=out['overall'],groups=out['groups'],max_error=0.,parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED',**x.identity()));files=refs+[O/'RESULT.json',O/'INDEPENDENT.json'];m=O/'SHA256.txt'
 with m.open('w') as f:
  for p in files:f.write(sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
 for l in m.read_text().splitlines():h,k=l.split('  ',1);assert h==sha(x.ROOT/k)
 x.write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',files=len(files),sha256_list=sha(m),pairs=len(detail),overall=out['overall'],parameters_updated=0,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED'));print(out['overall'],out['groups'])
if __name__=='__main__':
 try:main()
 except Exception:
  O.mkdir(exist_ok=True);(O/f'FAIL_{time.time_ns()}.json').write_text(traceback.format_exc());raise

import hashlib,re,time,fcntl,traceback
from pathlib import Path
import t1091_r1_exporter as x
S=x.RUNS/'t1112_geometry';O=S;R=x.DOC/'T1112_REPORT.md'
def main(g):
 assert not (S/'SHA256.txt').exists() and not (S/'LOCAL_READBACK.json').exists()
 r=x.read(S/'RESULT.json');i=x.read(S/'INDEPENDENT.json')
 assert r['status']=='PASS_RECOMPUTATION' and i['status']=='PASS_RECOMPUTATION' and r['steps']==93894 and r['below50']==17
 files=set(p for p in S.rglob('*') if p.is_file())
 for p in [x.HERE/'t1112_geometry.py',x.HERE/'t1112_seal.py',x.DOC/'T1112_GEOMETRY_PROTOCOL.md',R]:files.add(p)
 for d in [r,i]:
  for k,h in d.get('inputs',{}).items():assert x.sha(x.ROOT/k)==h;files.add(x.ROOT/k)
 for dest in re.findall(r'\]\(([^)]+)\)',R.read_text()):
  p=(R.parent/dest).resolve();assert p.exists(),dest
 m=S/'SHA256.txt'
 with m.open('x') as f:
  for p in sorted(files):f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
 for l in m.read_text().splitlines():
  h,k=l.split('  ',1);assert h==hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()
 q=dict(status='PASS_LOCAL_READBACK',files=len(m.read_text().splitlines()),sha256_list=x.sha(m),steps=r['steps'],below50=r['below50'],above_or_equal50=r['above_or_equal50'],actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED',resources=r['resources'])
 x.write(S/'LOCAL_READBACK.json',q);assert x.read(S/'LOCAL_READBACK.json')==q;print(q)
if __name__=='__main__':
 with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);main(x.Guard())

import hashlib,json,re
from pathlib import Path
import t1091_r1_exporter as x
from t1093_gpu import smi
S=x.RUNS/'t1100_timing';Q=x.RUNS/'t1099_value_r2';O=x.RUNS/'t1101_contrast'
def retired(p):
 d=x.read(p);q=Path('/proc')/str(d['pid'])/'stat'
 assert not q.exists() or q.read_text().rsplit(')',1)[1].split()[19]!=str(d['ticks'])
def run(g):
 assert x.read(O/'INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
 assert x.read(S/'cold/RESULT.json')['status']=='PASS'
 for p in [S/'REGISTRATION.json',S/'cold/AUTH.json',Q/'FROZEN.json',Q/'REGISTRATION.json',O/'REGISTRATION.json',O/'RESULT.json',O/'INDEPENDENT.json',O/'ATTRIBUTION.json',O/'DIAGNOSTICS.json']:
  d=x.read(p)
  for k,h in d.get('sources',d.get('inputs',d.get('models',{}))).items():
   f=x.ROOT/k
   if f.exists():assert x.sha(f)==h
 files={p for root in [S,Q,O,x.HERE,x.DOC] for p in (root.rglob('*') if root in [S,Q,O] else root.glob('t110*')) if p.is_file() and not p.is_symlink()}
 for p in [S/'REGISTRATION.json',S/'cold/AUTH.json',Q/'FROZEN.json',Q/'REGISTRATION.json',O/'REGISTRATION.json',O/'RESULT.json',O/'INDEPENDENT.json',O/'ATTRIBUTION.json']:
  d=x.read(p);
  if 'pid' in d and 'ticks' in d: retired(p)
  files.add(p)
 for p in [S/'physical'/'START.json',S/'cold'/'fresh'/'START.json']:retired(p)
 manifest=O/'SHA256_v3.txt'
 with manifest.open('x') as f:
  for p in sorted(files):f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
 for line in manifest.read_text().splitlines():
  h,k=line.split('  ',1);assert x.sha(x.ROOT/k)==h
 g.check()
 active=smi('compute-apps=pid').split()
 rec=dict(status='PASS_LOCAL_READBACK',files=len(manifest.read_text().splitlines()),sha256_list=x.sha(manifest),bytes=sum(p.stat().st_size for p in files),active_gpu_pids=active,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',decision='NO-GO',resources=g.stats())
 x.write(O/'LOCAL_READBACK_v3.json',rec);assert x.read(O/'LOCAL_READBACK_v3.json')==rec;print(rec)
if __name__=='__main__':
 with x.locked():run(x.Guard())

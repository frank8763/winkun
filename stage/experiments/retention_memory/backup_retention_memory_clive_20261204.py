"""Release backup for native consequence replay and its failed first implementation."""
from pathlib import Path
import hashlib, io, json, subprocess, tarfile, tempfile, time
ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261204/retention_memory_clive_20261204'
RUNS=[ROOT/'stage/runs/retention_memory_clive_20261204',ROOT/'stage/runs/retention_memory_clive_20261204_retry2']
SCRIPT_ROOT=ROOT/'stage/experiments/retention_memory'; GH=ROOT.parent/'outputs/stage_migration/tools/gh'; REPO='frank8763/winkun'; TAG='stage-retention-memory-clive-2026-12-04'; EXCLUDED={'BACKUP_MANIFEST.json','BACKUP_REMOTE_RECEIPT.json','BACKUP_READBACK_RECEIPT.json'}
def sha(path):
 h=hashlib.sha256();
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def members():
 paths=[]
 for base in [DOC,*RUNS,SCRIPT_ROOT]:
  if not base.exists(): continue
  for p in sorted(base.rglob('*')):
   if p.is_file() and p.name not in EXCLUDED and not p.name.endswith('.writing') and 't741_stochastic_recovery/extension.tmp' not in str(p): paths.append(p)
 return list(dict.fromkeys(paths))
def main():
 rows=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in members()]
 manifest={'schema':1,'tag':TAG,'members':rows,'source_bytes':sum(r['bytes'] for r in rows),'runs':[str(p.relative_to(ROOT)) for p in RUNS]}; mb=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode(); ms=hashlib.sha256(mb).hexdigest(); name=f'retention-memory-clive-20261204-{ms[:12]}.tar.zst'
 with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
  archive=Path(td)/name
  with archive.open('wb') as raw:
   proc=subprocess.Popen(['zstd','-q','-3','-T1','-c'],stdin=subprocess.PIPE,stdout=raw)
   with tarfile.open(fileobj=proc.stdin,mode='w|') as tar:
    for r in rows:
     data=(ROOT/r['path']).read_bytes(); assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256']; info=tarfile.TarInfo(r['path']); info.size=len(data); tar.addfile(info,io.BytesIO(data))
    info=tarfile.TarInfo('BACKUP_MANIFEST.json'); info.size=len(mb); tar.addfile(info,io.BytesIO(mb))
   proc.stdin.close(); assert proc.wait()==0
  digest=sha(archive); rel=subprocess.run([str(GH),'api',f'repos/{REPO}/releases/tags/{TAG}'],capture_output=True,text=True)
  if rel.returncode:
   create=subprocess.run([str(GH),'api','-X','POST',f'repos/{REPO}/releases','-f',f'tag_name={TAG}','-f','target_commitish=main','-f','name=Native consequence replay, 2026-12-04','-f','body=G, offline consequence and native consequence replay validation.'],capture_output=True,text=True)
   if create.returncode: raise RuntimeError(create.stderr or create.stdout)
  up=subprocess.run([str(GH),'release','upload',TAG,str(archive),'--repo',REPO],capture_output=True,text=True)
  if up.returncode: raise RuntimeError(up.stderr or up.stdout)
  rel=json.loads(subprocess.check_output([str(GH),'api',f'repos/{REPO}/releases/tags/{TAG}'],text=True)); asset=next(a for a in rel['assets'] if a['name']==name); assert asset['size']==archive.stat().st_size and asset.get('digest')=='sha256:'+digest
  rb=Path(td)/'readback.tar.zst'; subprocess.run(['curl','-fsSL','--retry','1','--connect-timeout','8','--max-time','35','--range',f'0-{archive.stat().st_size-1}','-o',str(rb),asset['browser_download_url']],check=True); assert sha(rb)==digest
  seen=[]
  with subprocess.Popen(['zstd','-dcq',str(rb)],stdout=subprocess.PIPE) as dec:
   with tarfile.open(fileobj=dec.stdout,mode='r|') as tar:
    for m in tar:
     data=tar.extractfile(m).read()
     if m.name=='BACKUP_MANIFEST.json': assert data==mb
     else:
      row=next(r for r in rows if r['path']==m.name); assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']; seen.append(m.name)
   assert dec.wait()==0 and seen==[r['path'] for r in rows]
  receipt={'state':'FULL_MEMBER_SHA_READBACK_VERIFIED','tag':TAG,'asset_id':asset['id'],'asset_name':name,'archive_sha256':digest,'archive_bytes':archive.stat().st_size,'members':len(rows),'source_bytes':manifest['source_bytes'],'manifest_sha256':ms,'verified_epoch':time.time()}
 (DOC/'BACKUP_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n'); (DOC/'BACKUP_REMOTE_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n'); (DOC/'BACKUP_READBACK_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n'); print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()

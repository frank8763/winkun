"""Release backup and complete member readback for T800."""
from pathlib import Path
import hashlib, io, json, subprocess, tarfile, tempfile, time
ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261205/t801_preupdate_native_retention'
RUN=ROOT/'stage/runs/t801_preupdate_native_retention'
PREF=ROOT/'stage/runs/t801_preupdate_native_retention_preflight'
SCRIPT=ROOT/'stage/experiments/t801_preupdate_native_retention'
GH=ROOT.parent/'outputs/stage_migration/tools/gh'; REPO='frank8763/winkun'; TAG='stage-t801-preupdate-native-retention-2026-12-05'
EX={'BACKUP_MANIFEST.json','BACKUP_REMOTE_RECEIPT.json','BACKUP_READBACK_RECEIPT.json'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def main():
 paths=[]
 for base in (DOC,RUN,PREF,SCRIPT):
  if base.exists(): paths += [p for p in sorted(base.rglob('*')) if p.is_file() and p.name not in EX and not p.name.endswith('.writing')]
 paths=list(dict.fromkeys(paths)); rows=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]
 manifest={'schema':1,'tag':TAG,'members':rows,'source_bytes':sum(r['bytes'] for r in rows)}; mb=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode(); ms=hashlib.sha256(mb).hexdigest(); name=f't801-preupdate-native-retention-20261205-{ms[:12]}.tar.zst'
 with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
  arc=Path(td)/name
  with arc.open('wb') as raw:
   proc=subprocess.Popen(['zstd','-q','-3','-T1','-c'],stdin=subprocess.PIPE,stdout=raw)
   with tarfile.open(fileobj=proc.stdin,mode='w|') as tar:
    for row in rows:
     data=(ROOT/row['path']).read_bytes(); assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']; info=tarfile.TarInfo(row['path']); info.size=len(data); tar.addfile(info,io.BytesIO(data))
    info=tarfile.TarInfo('BACKUP_MANIFEST.json'); info.size=len(mb); tar.addfile(info,io.BytesIO(mb))
   proc.stdin.close(); assert proc.wait()==0
  digest=sha(arc)
  rel=subprocess.run([str(GH),'api',f'repos/{REPO}/releases/tags/{TAG}'],capture_output=True,text=True)
  if rel.returncode:
   c=subprocess.run([str(GH),'api','-X','POST',f'repos/{REPO}/releases','-f',f'tag_name={TAG}','-f','target_commitish=main','-f',f'name=T801 pre-update native consequence retention, 2026-12-05','-f','body=Pre-update native consequence retention stress test with independent audit and readback.'],capture_output=True,text=True)
   if c.returncode: raise RuntimeError(c.stderr or c.stdout)
  u=subprocess.run([str(GH),'release','upload',TAG,str(arc),'--repo',REPO],capture_output=True,text=True)
  if u.returncode: raise RuntimeError(u.stderr or u.stdout)
  rel=json.loads(subprocess.check_output([str(GH),'api',f'repos/{REPO}/releases/tags/{TAG}'],text=True)); asset=next(a for a in rel['assets'] if a['name']==name); assert asset['size']==arc.stat().st_size and asset.get('digest')=='sha256:'+digest
  rb=Path(td)/'readback.tar.zst'; subprocess.run(['curl','-fsSL','--retry','2','--connect-timeout','8','--max-time','60','--range',f'0-{arc.stat().st_size-1}','-o',str(rb),asset['browser_download_url']],check=True); assert sha(rb)==digest; seen=[]
  with subprocess.Popen(['zstd','-dcq',str(rb)],stdout=subprocess.PIPE) as dec:
   with tarfile.open(fileobj=dec.stdout,mode='r|') as tar:
    for member in tar:
     data=tar.extractfile(member).read()
     if member.name=='BACKUP_MANIFEST.json': assert data==mb
     else:
      row=next(r for r in rows if r['path']==member.name); assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']; seen.append(member.name)
   assert dec.wait()==0 and seen==[r['path'] for r in rows]
  receipt={'state':'FULL_MEMBER_SHA_READBACK_VERIFIED','tag':TAG,'asset_id':asset['id'],'asset_name':name,'archive_sha256':digest,'archive_bytes':arc.stat().st_size,'members':len(rows),'source_bytes':manifest['source_bytes'],'manifest_sha256':ms,'verified_epoch':time.time()}
 (DOC/'BACKUP_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n'); (DOC/'BACKUP_REMOTE_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n'); (DOC/'BACKUP_READBACK_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n'); print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()

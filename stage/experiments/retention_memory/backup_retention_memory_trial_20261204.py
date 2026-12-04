from pathlib import Path
import hashlib,io,json,subprocess,tarfile,tempfile,time,shutil
ROOT=Path(__file__).resolve().parents[3]; DOC=ROOT/'stage/docs/day_20261204/retention_memory_trial'; RUN=ROOT/'stage/runs/retention_memory_trial_20261204'; GH=ROOT.parent/'outputs/stage_migration/tools/gh'; REPO='frank8763/winkun'; TAG='stage-retention-memory-trial-2026-12-04'
EX={'BACKUP_MANIFEST.json','BACKUP_REMOTE_RECEIPT.json','BACKUP_READBACK_RECEIPT.json'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def files():
 out=[]
 for base in (DOC,RUN,ROOT/'stage/experiments/retention_memory'):
  for p in sorted(base.rglob('*')):
   if p.is_file() and p.name not in EX and not p.name.endswith('.writing') and 't741_stochastic_recovery' not in str(p):out.append(p)
 return list(dict.fromkeys(out))
def main():
 rows=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files()]
 manifest={'schema':1,'tag':TAG,'members':rows,'source_bytes':sum(r['bytes'] for r in rows)}; mb=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode(); mh=hashlib.sha256(mb).hexdigest(); name=f'retention-memory-trial-20261204-{mh[:12]}.tar.zst'
 with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
  td=Path(td); arc=td/name; out=arc.open('wb'); proc=subprocess.Popen(['zstd','-q','-3','-T1','-c'],stdin=subprocess.PIPE,stdout=out)
  with tarfile.open(fileobj=proc.stdin,mode='w|') as tar:
   for r in rows:
    data=(ROOT/r['path']).read_bytes(); assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256']; i=tarfile.TarInfo(r['path']);i.size=len(data);tar.addfile(i,io.BytesIO(data))
   i=tarfile.TarInfo('BACKUP_MANIFEST.json');i.size=len(mb);tar.addfile(i,io.BytesIO(mb))
  proc.stdin.close();assert proc.wait()==0;out.close(); arsha=sha(arc); rel=subprocess.run([str(GH),'api',f'repos/{REPO}/releases/tags/{TAG}'],capture_output=True,text=True)
  if rel.returncode: subprocess.run([str(GH),'api','-X','POST',f'repos/{REPO}/releases','-f',f'tag_name={TAG}','-f','target_commitish=main','-f','name=Retention memory trial, 2026-12-04','-f','body=Partial zero-physics and native evidence with preserved engineering failure.'],check=True,capture_output=True,text=True)
  subprocess.run([str(GH),'release','upload',TAG,str(arc),'--repo',REPO],check=True,capture_output=True,text=True)
  rel=json.loads(subprocess.check_output([str(GH),'api',f'repos/{REPO}/releases/tags/{TAG}'],text=True)); assets=rel['assets']; a=next(x for x in assets if x['name']==name); assert a['size']==arc.stat().st_size and a.get('digest')=='sha256:'+arsha
  rb=td/'rb'; subprocess.run(['curl','-fsSL','--retry','4','--range',f'0-{arc.stat().st_size-1}','-o',str(rb),a['browser_download_url']],check=True); assert sha(rb)==arsha
  with subprocess.Popen(['zstd','-dcq',str(rb)],stdout=subprocess.PIPE) as pr:
   with tarfile.open(fileobj=pr.stdout,mode='r|') as tar:
    seen=[]
    for m in tar:
     data=tar.extractfile(m).read();
     if m.name=='BACKUP_MANIFEST.json':assert data==mb
     else:r=next(x for x in rows if x['path']==m.name);assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256'];seen.append(m.name)
   assert pr.wait()==0 and seen==[r['path'] for r in rows]
 receipt={'state':'FULL_MEMBER_SHA_READBACK_VERIFIED','tag':TAG,'asset_id':a['id'],'asset_name':name,'archive_sha256':arsha,'archive_bytes':arc.stat().st_size,'members':len(rows),'manifest_sha256':mh,'verified_epoch':time.time()};
 (DOC/'BACKUP_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n');(DOC/'BACKUP_REMOTE_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n');(DOC/'BACKUP_READBACK_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()

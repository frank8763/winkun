"""Verify the independent reading guide and its example calculations, with no model calls."""
from pathlib import Path
import os,sys,zipfile,json,hashlib,io,contextlib,subprocess,math
import t1090_supplement_links as check
d,p,s,e,q=[Path(os.environ[k]) for k in ('D','P','F','E','Q')]
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(path):return sha(path.read_bytes())
def get(name):return json.loads(name.read_bytes())
all_outputs=get(q/'LOCAL_READBACK.json')['members']
assert all(digest(Path(a['path']))==a['sha256'] for a in all_outputs)
reader=check.loader(s)
guide=(p/'README.md').read_text()
out=(p/'attempt_01.log').read_bytes()
assert subprocess.check_output([sys.executable,'-I','-B',str(e/'t1090_supplement_links.py'),str(s)])==out
# Compare sets from the previously sealed per-case lists, independently of the score loop.
x=reader(10,'records'); saved=reader(10,'expected')
n=0
for k,tag in [('H1','retrospective'),('H2','independent')]:
 arm=reader(6,tag+'_outcomes')
 a,b=[saved['late'][k]['9'][key]['U'] for key in ['Cruise','Predict']]
 for label in ['missed','incorrect']:
  for i in sorted(set(a[label]) ^ set(b[label])):
   scores=[x['late'][k]['cuts']['9'][m]['bound'][i] for m in ('Cruise','Predict')]
   row=arm[i]['arms'][3]
   assert row['arrive'] and scores[0]<.05<scores[1]
   measured=min(row['gaps'])
   assert (measured>=.05)==(label=='missed')
   verdict='Recovered qualifying U' if measured>=.05 else 'False permission'
   assert f'|{k}|L{i:02d}|{1000*measured:.4f}|{1000*scores[0]:.4f}|{1000*scores[1]:.4f}|{verdict}|' in guide
   n+=1
assert n==5
for t in ['0.3264','0.2978','0.3826','49.4563','46.7700','46.0096']:
 assert t in guide and t.encode() in out
# Synthetic corruptions on new in-memory copies only. Never change an archive.
def corrupt(n,key):
 def load(i,stem):
  g=reader(i,stem)
  if (n,key)==(i,stem):
   if n==6:g[0]['arms'][2],g[0]['arms'][3]=g[0]['arms'][3],g[0]['arms'][2]
   if n==9:g['groups']['dev']['labels'][2][0][0]*=.001
   if n==10:g['dev'][119]['truth']=[True,True]
  return g
 return load
rejected=[]
for patch,reason in [((6,'independent_outcomes'),'S6 minimum'),((9,'inputs'),'Travel mismatch'),((10,'records'),'observed')]:
 try:
  with contextlib.redirect_stdout(io.StringIO()):check.crosscheck(corrupt(*patch))
 except ValueError as issue:
  assert reason in str(issue)
  rejected.append(str(issue))
 else:raise AssertionError(patch)
print('Three in-memory corruptions rejected',rejected)
files={'README.md':guide.encode(),'check_links.py':(e/'t1090_supplement_links.py').read_bytes(),'expected.txt':out}
files['SHA256SUMS']=''.join(sha(v)+'  '+k+'\n' for k,v in files.items()).encode()
assert all(not any(w in v.lower() for w in (b'/home/', b'linghu', b'@gmail',b'@gznu')) for v in files.values())
archive=d/'T1090_Reader_Check.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
 for k,v in files.items():z.writestr(k,v)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None and len(z.namelist())==4
 for k,v in files.items():assert z.read(k)==v
 z.extractall(p/'unpacked')
assert subprocess.check_output([sys.executable,'-I','-B',str((p/'unpacked/check_links.py').resolve()),str((d/'Stage_RAS_Review_T1090.zip').resolve())],cwd=p/'unpacked')==out
print('Cross-check passed on intact nested archives and loose supplements. All 5 discordances match the saved failure lists.')

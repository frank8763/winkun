"""Recoverable Stage evidence only. Maintenance has no simulation or optimizer imports."""
from pathlib import Path
import http.client
import io,gzip,tarfile,hashlib,subprocess,os,json,time,sys,re,shutil
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t817_direction_control'))
import t1178_control as ctl
DOC=ROOT/'stage/docs/archive_20261227'
RUN=ROOT/'stage/runs/t817_direction_control'
CUT=1798334400
def check():
    if not __debug__:raise RuntimeError('verification requires Python assertions')
    assert Path.cwd()==ROOT and os.sched_getaffinity(0)=={14}
    assert shutil.disk_usage(ROOT).free>40*2**30
    if len(sys.argv)>1 and sys.argv[1] not in ('restore','verify') and time.time()>CUT:raise TimeoutError('maintenance bound')
    snap=ctl.isolation.snapshot()
    overlap=[v['physical_overlap_cpus'] for v in snap['other_compute_metadata']]
    overlap.extend(v['stage_physical_overlap'] for v in snap['phase_snapshot']['phase_process_metadata_only'])
    if any({14,30}.intersection(c) for c in overlap):raise RuntimeError('maintenance CPU busy')
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>4*2**20
    for folder in RUN.glob('t13*'):
        if (folder/'REGISTRATION.json').exists() and not (folder/'CLOSEOUT.json').exists() and not list(folder.glob('FAILURE*')):
            raise RuntimeError('unclosed registration '+folder.name)
def ready():
    assert not ctl.cmd('systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend')
    check()
def digest(blob):return hashlib.sha256(blob).hexdigest()
def save(p,z):
    if p.exists():assert ctl.load(p)==z;return
    check()
    ctl.put(p,z)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def existing():
    return {p.decode() for p in subprocess.check_output(['git','--no-optional-locks','ls-files','-z']).split(b'\0') if p}
def relative(p):
    assert p.is_file() and not p.is_symlink() and p.resolve()==p and p.is_relative_to(ROOT)
    return str(p.relative_to(ROOT))
def safe_row(p):
    return dict(path=relative(p),sha256=sha(p),bytes=p.stat().st_size)
def verify_rows(rows):
    for i,r in enumerate(rows):
        if i%64==0:check()
        p=ROOT/r['path']
        assert relative(p)==r['path'] and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
def git(*args):
    return subprocess.check_output(['git','--no-optional-locks',*args],env=dict(os.environ,GIT_TERMINAL_PROMPT='0'),timeout=120).decode().strip()
def exact_git(paths):
    head=git('rev-parse','HEAD')
    assert git('remote','get-url','origin')=='https://github.com/frank8763/winkun.git'
    assert head==git('ls-remote','origin','refs/heads/main').split()[0]
    for p in paths:
        name=relative(p)
        assert git('rev-parse',head+':'+name)==git('hash-object',name)
    return head
import urllib.request, urllib.error, urllib.parse
BASE='https://api.github.com/repos/frank8763/winkun'
TAG='stage-evidence-2026-12-27'
def token():
 data=subprocess.run(['git','credential','fill'],input=b'protocol=https\nhost=github.com\npath=frank8763/winkun.git\n\n',capture_output=True,timeout=15,check=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).stdout
 return dict(k.split(b'=',1) for k in data.splitlines() if b'=' in k)[b'password'].decode()
class StopRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args):return None
def api(path,data=None,binary=False,tok=None,limit=100*2**20,direct=False):
 url=path if path.startswith('https:') else BASE+'/'+path
 assert url.startswith((BASE+'/','https://uploads.github.com/repos/frank8763/winkun/'))
 headers={'User-Agent':'Stage-evidence-backup','Accept':'application/octet-stream' if binary else 'application/vnd.github+json','Authorization':'Bearer '+(tok or token())}
 if isinstance(data,dict):headers['Content-Type']='application/json';data=json.dumps(data).encode()
 elif data is not None:headers['Content-Type']='application/octet-stream'
 req=urllib.request.Request(url,data,headers)
 opts=[urllib.request.ProxyHandler({})] if direct else []
 try:r=urllib.request.build_opener(*opts,StopRedirect()).open(req,timeout=90)
 except urllib.error.HTTPError as e:
  if not (binary and data is None and e.code in [301,302,303,307,308]):raise
  loc=e.headers['Location'];p=urllib.parse.urlsplit(loc)
  assert p.scheme=='https' and p.hostname in ('release-assets.githubusercontent.com','objects.githubusercontent.com')
  r=urllib.request.build_opener(*opts,StopRedirect()).open(urllib.request.Request(loc,headers={'User-Agent':'Stage-evidence-backup'}),timeout=90)
 with r:
  v=r.read(limit+1)
  assert len(v)<=limit
 return v if binary else json.loads(v)

def net(path,tok,binary=False,limit=100*2**20):
    error=None
    for i in range(4):
        check()
        try:return api(path,tok=tok,binary=binary,limit=limit,direct=bool(i%2))
        except (OSError,TimeoutError,urllib.error.HTTPError, http.client.IncompleteRead) as e:
            error=e
            if getattr(e,'code',None) in [401,403,404]:break
            time.sleep(1+i)
    raise RuntimeError('GitHub read failure '+str(getattr(error,'code',type(error).__name__)))
def release(tok,commit):
    path='releases/tags/'+TAG
    try:rel=api(path,tok=tok)
    except urllib.error.HTTPError as e:
        if e.code!=404:raise
        check()
        rel=api('releases',dict(tag_name=TAG,target_commitish=commit,name='Stage research evidence · 2026-12-27',
                body='Checksummed Stage offline evidence and historical trajectory archives. The research pilot did not pass the safety criteria. The retained policy is unchanged. See stage/docs/archive_20261227 for checksums and recovery instructions.',
                draft=False,prerelease=True,make_latest='false'),tok=tok)
    assert rel['tag_name']==TAG and rel['prerelease'] and not rel['draft']
    return rel
def recover_tar(blob,rows):
    expected={r['path']:(r['sha256'],r['bytes']) for r in rows}
    assert len(expected)==len(rows)
    seen=set()
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tf:
        for item in tf:
            assert item.isfile() and item.name in expected and item.name not in seen
            assert item.size==expected[item.name][1]
            data=tf.extractfile(item).read()
            assert len(data)==item.size and digest(data)==expected[item.name][0]
            seen.add(item.name)
    assert seen==set(expected)
def packed(rows):
    f=io.BytesIO()
    with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,compresslevel=3) as g:
        with tarfile.open(fileobj=g,mode='w',format=tarfile.PAX_FORMAT) as tf:
            for i,r in enumerate(rows):
                if i%32==0:check()
                p=ROOT/r['path']
                data=p.read_bytes()
                assert relative(p)==r['path'] and digest(data)==r['sha256'] and len(data)==r['bytes']
                m=tarfile.TarInfo(r['path']);m.size=len(data);tf.addfile(m,io.BytesIO(data))
    return f.getvalue()
def upload(rel,tok,name,blob,rows=None):
    expected=digest(blob)
    assert len(blob)<=96*2**20
    url='https://uploads.github.com/repos/frank8763/winkun/releases/'+str(rel['id'])+'/assets?name='+name
    for trial in range(4):
        check()
        obj=next((v for v in rel['assets'] if v['name']==name),None)
        if obj is None:
            try:obj=api(url,blob,tok=tok,direct=bool(trial%2))
            except (OSError,urllib.error.HTTPError) as exc:
                print('transport',name,type(exc).__name__,getattr(exc,'code',None),flush=True)
                time.sleep(2)
                rel=net('releases/tags/'+TAG,tok)
                continue
        assert obj['state']=='uploaded' and obj['size']==len(blob) and obj.get('digest')=='sha256:'+expected,(name,obj['state'])
        raw=net('releases/assets/'+str(obj['id']),tok,True)
        assert len(raw)==len(blob) and digest(raw)==expected and raw==blob
        if rows:recover_tar(raw,rows)
        return dict(name=name,asset_id=obj['id'],url=obj['browser_download_url'],sha256=expected,bytes=len(blob),
                    verified='download_sha256_and_members' if rows else 'download_bytes_and_sha256')
    raise RuntimeError('Upload unresolved '+name)

def risks(data):
 rules=[rb'(?i)(gh[pousr]_[a-z0-9]{25,}|github_pat_[a-z0-9_]{25,}|sk-[a-z0-9_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY|\bAKIA[A-Z0-9]{16}\b|(?:https?://)[^\s/@]{2,}:[^\s/@]{3,}@|[?&](?:X-Amz-Credential|X-Amz-Signature|sig|access_token)=[a-zA-Z0-9%/+=_-]{12,}|(?:password|passwd|api_key|access_token|secret_key|authorization)\s*["\x27]?\s*[:=]\s*["\x27](?:Bearer )?[a-zA-Z0-9_+/-]{16,})',rb'(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b',rb'\x00']
 return [i for i,r in enumerate(rules) if re.search(r,data)]


def snapshot():
    # Keep the active study live. The archive copies selected closed files only.
    b=RUN/'t1323_shared_cone'
    assert (b/'RECEIPT.sha256').exists() and not list(b.glob('FAILURE*'))
    protected={s[66:] for s in (b/'SHA256.txt').read_text().splitlines()}
    tracked=existing()
    groups={}
    latest=[]
    for d in sorted(RUN.glob('t13*')):
        if not re.match('t13(1[5-9]|2[0-3])a?_',d.name):continue
        assert (d/'CLOSEOUT.json').exists()
        if d.name=='t1315_direct_policy':
            candidates=[d/'FAILURE.json']
            pins={}
        else:
            pins={s[66:]:s[:64] for f in ('RECEIPT.sha256','SHA256.txt') for s in (d/f).read_text().splitlines()}
            candidates=[ROOT/n for n in pins if (ROOT/n).parent==d and Path(n).suffix in ('.md','.json','.npy','.txt')]
            candidates.append(d/'RECEIPT.sha256')
        for p in sorted(candidates):
            if re.search('EVAL|IDENTITY|ADMIT|PIDS|_END|_START|CLOSEOUT|^ADMISSION',p.name,re.I):continue
            if p.stat().st_size>48*2**20:raise ValueError(p.name)
            if len(latest)%64==0:check()
            r=safe_row(p)
            if r['path'] in pins:assert r['sha256']==pins[r['path']]
            if p.suffix!='.npy':assert not risks(p.read_bytes()),p.name
            latest.append(r)
    groups['offline']=latest
    for label in ['t959_paired','t968_pair','t969_scale']:
        d=RUN/label
        m=ctl.load(d/'LOCAL_READBACK.json')
        assert m['state']=='LOCAL_SHA256_READBACK_PASS'
        rows=[]
        for r in m['members']:
            p=ROOT/r['path']
            if not p.is_relative_to(d) or p.name not in ('physics.f64','pose.f64','geometry.npy','geometry.npy.z'):continue
            assert r['path'] not in protected and r['path'] not in tracked
            assert p.stat().st_size==r['bytes'] and p.stat().st_nlink==1 and relative(p)==r['path']
            assert r['bytes']<48*2**20 and r['bytes']>0
            rows.append({k:r[k] for k in ('path','sha256','bytes')})
        assert rows
        groups[label]=sorted(rows,key=lambda r:r['path'])
    batches=[]
    for k,rows in groups.items():
        size=0;batch=[]
        for row in rows:
            if batch and (size+row['bytes']>48*2**20 or len(batch)>=1800):
                batches.append(dict(group=k,rows=batch));batch=[];size=0
            batch.append(row);size+=row['bytes']
        if batch:batches.append(dict(group=k,rows=batch))
    paths=[r['path'] for b in batches for r in b['rows']]
    assert len(paths)==len(set(paths)) and len(batches)<100
    print('packs',len(batches),{k:(len(v),sum(r['bytes'] for r in v)) for k,v in groups.items()},flush=True)
    save(DOC/'PLAN.json',dict(tag=TAG,batches=batches,active='offline',cold_candidates=['t959_paired','t968_pair','t969_scale'],
             source_receipt=sha(b/'RECEIPT.sha256')))
def publish():
    plan=ctl.load(DOC/'PLAN.json')
    assert plan['tag']==TAG
    assert not (DOC/'REMOTE.json').exists()
    commit=exact_git([DOC/'PLAN.json',Path(__file__).resolve()])
    tok=token();rel=release(tok,commit)
    index=[]
    made=0
    for j,b in enumerate(plan['batches']):
        path=DOC/'receipts'/('%03d.json'%j)
        proof=digest(json.dumps(b,sort_keys=True).encode())
        if path.exists():
            r=ctl.load(path);assert r['plan_sha']==proof and r['asset']['verified']=='download_sha256_and_members'
        else:
            if made>=int(sys.argv[2]):return
            check();blob=packed(b['rows'])
            name='stage-%s-%03d-%s.tar.gz'%(b['group'],j,digest(blob)[:16])
            z=upload(rel,tok,name,blob,b['rows'])
            r=dict(plan_sha=proof,asset=z,original_bytes=sum(o['bytes'] for o in b['rows']),members=len(b['rows']))
            save(path,r)
            made+=1
            print('VERIFIED',j,name,len(blob),len(b['rows']),flush=True)
        index.append(r)
    records=dict(tag=TAG,commit=rel['target_commitish'],plan_sha=sha(DOC/'PLAN.json'),assets=index)
    save(DOC/'INDEX.json',records)
    payload=gzip.compress(json.dumps(dict(plan=plan,index=records),sort_keys=True,separators=(',',':')).encode(),mtime=0)
    root=upload(net('releases/tags/'+TAG,tok),tok,'restore-index-'+digest(payload)[:16]+'.json.gz',payload)
    save(DOC/'REMOTE.json',dict(index=root,tag=TAG,members=sum(r['members'] for r in index),bytes=sum(r['original_bytes'] for r in index)))
    print('release complete',len(index),flush=True)
def restore(name):
    plan=ctl.load(DOC/'PLAN.json')
    index=ctl.load(DOC/'INDEX.json')
    assert index['plan_sha']==sha(DOC/'PLAN.json')
    picks=[(r,b,index['assets'][i]) for i,b in enumerate(plan['batches']) for r in b['rows'] if r['path']==name]
    assert len(picks)==1
    row,b,a=picks[0]
    p=ROOT/name
    assert p.resolve()==p and p.is_relative_to(RUN) and not p.is_symlink()
    if p.exists():
        assert safe_row(p)==row
        return
    z=a['asset'];raw=net('releases/assets/'+str(z['asset_id']),token(),True)
    assert digest(raw)==z['sha256']
    recover_tar(raw,b['rows'])
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        payload=tf.extractfile(name).read()
    assert digest(payload)==row['sha256'];check()
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:
        f.write(payload);f.flush();os.fsync(f.fileno())
    assert safe_row(p)==row
    print('restored',name)

if __name__=='__main__':
    with ctl.locked():
        ready()
        if sys.argv[1:]==['snapshot']:
            assert not (DOC/'PLAN.json').exists()
            snapshot()
        elif len(sys.argv)==3 and sys.argv[1]=='publish' and 1<=int(sys.argv[2])<=99:
            publish()
        elif len(sys.argv)==3 and sys.argv[1]=='restore':
            restore(sys.argv[2])
        else:raise SystemExit('snapshot | publish MAX_NEW_PACKS | restore RELATIVE_PATH')

"""Completed Stage evidence backup: bounded RAM, remote readback, no deletion."""
from pathlib import Path
import hashlib, io, json, os, signal, subprocess, tarfile, time, traceback
import urllib.request, urllib.error, urllib.parse, fcntl

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT/'stage/docs/weekend_20261127_29/github_sync_20261128'
WEEK = DOC.parent
GH = ROOT.parent/'outputs/stage_migration/tools/gh'
API = 'https://api.github.com/repos/frank8763/winkun/'
TAG = 'stage-completed-evidence-2026-11-28'
PART = 4*2**20

def read(p): return json.loads(p.read_text())
def save(p, x):
    t=Path(str(p)+'.writing'); t.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n'); t.replace(p)
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def guard():
    assert time.time()<read(DOC/'AUTHORIZATION.json')['transport_stop']
    assert not (WEEK/'extension_until_monday/USER_STOP.json').exists()
    units=read(WEEK/'REGISTERED_UNITS.json')['units']
    units=[u for u in units if u!='stage-completed-evidence-sync.service']
    s=subprocess.check_output(['systemctl','--user','show',*units,'-p','MainPID','-p','ActiveState'],text=True)
    assert s.count('MainPID=0')==len(units) and s.count('ActiveState=inactive')==len(units)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k): return None

def request(method,url,data=None,binary=False):
    guard()
    host=urllib.parse.urlparse(url).hostname
    assert host in ['api.github.com','uploads.github.com']
    token=subprocess.check_output([str(GH),'auth','token','--hostname','github.com'],text=True,stderr=subprocess.DEVNULL).strip()
    headers={'Authorization':'Bearer '+token,'User-Agent':'Stage-completed-evidence-sync',
             'Accept':'application/octet-stream' if binary else 'application/vnd.github+json'}
    if isinstance(data,dict): data=json.dumps(data).encode(); headers['Content-Type']='application/json'
    elif data is not None: headers['Content-Type']='application/octet-stream'
    req=urllib.request.Request(url,data=data,headers=headers,method=method)
    try: response=urllib.request.build_opener(NoRedirect()).open(req,timeout=60)
    except urllib.error.HTTPError as e:
        if not (binary and method=='GET' and e.code in [301,302,303,307,308]): raise
        location=e.headers['Location']
        assert urllib.parse.urlparse(location).hostname in ['release-assets.githubusercontent.com','objects.githubusercontent.com']
        # Never forward GitHub credentials to the signed asset host.
        last=None
        for attempt in range(6):
            try:
                response=urllib.request.urlopen(urllib.request.Request(location,headers={'User-Agent':'Stage-completed-evidence-sync'}),timeout=60)
                break
            except (urllib.error.URLError,TimeoutError,OSError) as exc:
                last=exc
                time.sleep(min(8, 1+attempt))
        else:
            raise last
    with response:
        b=response.read(16*2**20+1); assert len(b)<=16*2**20
    return b if binary else json.loads(b)

def inventory():
    guard(); result=[]
    known={}
    accepted={'FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED','PUBLISHED_FULL_REMOTE_READBACK_VERIFIED'}
    for p in (ROOT/'stage/docs').rglob('source_manifest*.json'):
        receipt=p.with_name(p.name.replace('source_manifest','release_receipt',1))
        if not receipt.exists(): continue
        try:
            if read(receipt).get('state') not in accepted: continue
            x=read(p); rows=x.get('files',[]) if isinstance(x,dict) else x
            for row in rows:
                if isinstance(row,dict) and {'path','sha256','bytes'}<=row.keys(): known[row['path']]=row
        except (ValueError,KeyError,TypeError): continue
    for p in sorted((ROOT/'stage/runs').rglob('*')):
        if not p.is_file() or p.is_symlink() or p.suffix in ['.pyc','.lock','.partial']: continue
        name=str(p.relative_to(ROOT)); st=p.stat(); h=file_sha(p)
        prior=known.get(name)
        result.append(dict(path=name,bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=h,
                           prior_verified=bool(prior and prior['sha256']==h and prior['bytes']==st.st_size)))
    save(DOC/'INVENTORY.json',dict(epoch=time.time(),files=result,originals_deleted=0))
    return result

def verify_tar(blob,rows):
    expected={x['path']:x for x in rows}; seen=set()
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in expected and member.name not in seen
            b=tar.extractfile(member).read(); row=expected[member.name]
            assert len(b)==row['bytes'] and sha(b)==row['sha256']; seen.add(member.name)
    assert seen==set(expected)

def main():
    os.sched_setaffinity(0,{15}); guard()
    deadline=read(DOC/'AUTHORIZATION.json')['transport_stop']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Fixed transport cutoff')))
    signal.alarm(max(1,int(deadline-time.time())))
    with (ROOT/'stage/runs/.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=read(DOC/'INVENTORY.json')['files'] if (DOC/'INVENTORY.json').exists() else inventory()
        # Recent T763 first. A single content object may serve byte-identical aliases.
        pending=sorted([x for x in rows if not x['prior_verified']],key=lambda x:(not x['path'].startswith('stage/runs/t763_'),x['path']))
        unique={}; aliases={}
        for x in pending:
            key=(x['sha256'],x['bytes'])
            if key in unique: aliases[x['path']]=unique[key]['path']
            else: unique[key]=x
        files=list(unique.values()); batches=[]; batch=[]; n=0
        for x in files:
            if x['bytes']>32*2**20:
                if batch: batches.append(batch); batch=[]; n=0
                batches.append([x]); continue
            if batch and n+x['bytes']>32*2**20: batches.append(batch); batch=[]; n=0
            batch.append(x); n+=x['bytes']
        if batch: batches.append(batch)
        save(DOC/'PLAN.json',dict(files=len(rows),prior_verified=sum(x['prior_verified'] for x in rows),
            pending_files=len(pending),unique_pending=len(files),aliases=aliases,batches=len(batches),
            source_bytes=sum(x['bytes'] for x in files),temporary_disk_archive_bytes=0,originals_deleted=0))
        try: release=request('GET',API+'releases/tags/'+TAG)
        except urllib.error.HTTPError as e:
            if e.code!=404: raise
            release=request('POST',API+'releases',dict(tag_name=TAG,target_commitish='main',
                name='Stage completed experiments: original evidence and restore manifests',draft=False,
                body='Completed Stage experiments only. Original models, raw records, failures and manifests. Each receipt requires remote byte readback plus hashes. No Phase or chats. Local originals retained. Scientific outcomes are documented separately; upload is not a new scientific result.'))
        assets=[]
        for page in range(1,101):
            a=request('GET',API+f"releases/{release['id']}/assets?per_page=100&page={page}");assets+=a
            if len(a)<100:break
        receipts=[]
        for i,group in enumerate(batches):
            guard(); dest=DOC/f'batch_{i:04d}.json'
            if dest.exists() and read(dest).get('state')=='FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED':
                receipts.append(read(dest));continue
            big=len(group)==1 and group[0]['bytes']>32*2**20
            blob=None
            if not big:
                buf=io.BytesIO()
                with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=1) as tar:
                    for x in group:
                        p=ROOT/x['path'];b=p.read_bytes();assert len(b)==x['bytes'] and sha(b)==x['sha256']
                        info=tarfile.TarInfo(x['path']);info.size=len(b);info.mode=0o644;info.mtime=0;tar.addfile(info,io.BytesIO(b))
                blob=buf.getvalue();verify_tar(blob,group);total=len(blob);digest=sha(blob)
            else:
                p=ROOT/group[0]['path'];assert file_sha(p)==group[0]['sha256'];total=p.stat().st_size;digest=group[0]['sha256']
            parts=[];remote=[];rh=hashlib.sha256()
            for k,start in enumerate(range(0,total,PART)):
                guard()
                if big:
                    with p.open('rb') as f:f.seek(start);part=f.read(PART)
                else:part=blob[start:start+PART]
                name=f'batch{i:04d}-{digest[:16]}-part{k:03d}-{sha(part)[:12]}.bin'
                a=next((a for a in assets if a['name']==name),None)
                if a is None:
                    try:
                        a=request('POST',f"https://uploads.github.com/repos/frank8763/winkun/releases/{release['id']}/assets?name="+urllib.parse.quote(name),part)
                    except (OSError,urllib.error.URLError):
                        # Resolve ambiguous writes by exact name before any retry.
                        found=[]
                        for page in range(1,101):
                            z=request('GET',API+f"releases/{release['id']}/assets?per_page=100&page={page}");found+=z
                            if len(z)<100:break
                        a=next((z for z in found if z['name']==name),None)
                        if a is None:a=request('POST',f"https://uploads.github.com/repos/frank8763/winkun/releases/{release['id']}/assets?name="+urllib.parse.quote(name),part)
                    assets.append(a)
                assert a['size']==len(part) and a.get('digest')=='sha256:'+sha(part)
                b=request('GET',API+f"releases/assets/{a['id']}?readback={time.time_ns()}",binary=True)
                assert b==part;rh.update(b)
                if not big: remote.append(b)
                parts.append(dict(order=k,asset_id=a['id'],url=a['browser_download_url'],bytes=len(part),sha256=sha(part)))
                save(DOC/'PROGRESS.json',dict(state='UPLOADING_AND_READBACK',batch=i,total_batches=len(batches),part=k,parts_total=(total+PART-1)//PART,completed_batches=len(receipts),epoch=time.time()))
            assert rh.hexdigest()==digest
            if not big:verify_tar(b''.join(remote),group)
            for x in group:
                p=ROOT/x['path'];assert p.stat().st_size==x['bytes'] and file_sha(p)==x['sha256']
            receipt=dict(state='FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED',batch=i,epoch=time.time(),
                encoding='original_file_binary_parts' if big else 'gzip_tar_binary_parts',members=group,
                parts=parts,bytes=total,sha256=digest,url=release['html_url'],originals_deleted=0,temporary_disk_archive_bytes=0)
            save(dest,receipt);receipts.append(receipt)
            print(json.dumps(dict(batch=i+1,total=len(batches),members=len(group),bytes=total,state='VERIFIED')),flush=True)
        guard()
        index=dict(state='ALL_SELECTED_EVIDENCE_REMOTE_READBACK_VERIFIED',epoch=time.time(),release=release['html_url'],
            inventory='INVENTORY.json',plan='PLAN.json',batches=[f'batch_{x["batch"]:04d}.json' for x in receipts],
            aliases=aliases,originals_deleted=0,temporary_disk_archive_bytes=0,
            restore='Download each batch parts in order; verify part and combined SHA256. Decode gzip tar batches or restore original-file batches. Verify every member, then copy identical content for aliases. Previously verified files use their earlier receipts.')
        save(DOC/'RESTORE_INDEX.json',index)
        save(DOC/'PROGRESS.json',dict(state='COMPLETE',epoch=time.time(),batches=len(receipts)))
        # Publish the complete local restore metadata as a final small Release asset.
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=1) as tar:
            for p in sorted(DOC.glob('*.json')):tar.add(p,arcname=p.name,recursive=False)
        b=buf.getvalue();assert len(b)<16*2**20
        name='restore-metadata-'+sha(b)[:16]+'.tar.gz'
        a=request('POST',f"https://uploads.github.com/repos/frank8763/winkun/releases/{release['id']}/assets?name="+name,b)
        rb=request('GET',API+f"releases/assets/{a['id']}?readback={time.time_ns()}",binary=True);assert rb==b
        save(DOC/'REMOTE_INDEX_RECEIPT.json',dict(state='FULL_REMOTE_INDEX_READBACK_VERIFIED',url=a['browser_download_url'],bytes=len(b),sha256=sha(b),epoch=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_deleted=0,partial_assets_preserved=True));raise

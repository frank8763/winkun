"""Build a recoverable Stage snapshot using verified prior objects and new Release packs."""
from pathlib import Path
import concurrent.futures
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
DOC = Path('stage/docs/closeout_20261202')
RUNS = Path('stage/runs')
OLD = Path('stage/docs/weekend_20261127_29/github_sync_20261128')
TAG = 'stage-evidence-closeout-2026-12-02'
REPO = 'frank8763/winkun'
API = 'https://api.github.com/repos/' + REPO
GH = str(ROOT.parent / 'outputs/stage_migration/tools/gh')
CATALOG = DOC / 'RESTORE_CATALOG.json.gz'
RECEIPTS = DOC / 'packs'
VALID = 'FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED'
DOWNLOAD_SLOTS = threading.Semaphore(4)
DOWNLOAD_ENV = dict(os.environ)
os.environ.update(NO_PROXY='*', no_proxy='*')

def read(path):
    return json.loads(Path(path).read_bytes())

def digest(path):
    with path.open('rb') as stream:
        # Python versions used by the migrated Stage host may predate
        # hashlib.file_digest; retain the same streaming semantics.
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()

def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + '.writing')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def previously_verified():
    known = {}
    docs = Path('stage/docs')
    for manifest in sorted(docs.rglob('source_manifest*.json')):
        receipt = manifest.with_name(manifest.name.replace('source_manifest','release_receipt',1))
        if not receipt.exists():
            continue
        r = read(receipt)
        if r.get('state') not in (VALID,'PUBLISHED_FULL_REMOTE_READBACK_VERIFIED') or not (r.get('parts') or r.get('asset_id')):
            continue
        if r.get('manifest_sha256') and digest(manifest) != r['manifest_sha256']:
            continue
        data = read(manifest)
        for row in data.get('files',[]) if isinstance(data,dict) else data:
            if isinstance(row,dict) and {'sha256','bytes','path'} <= row.keys():
                known[row['sha256'],row['bytes']] = [str(receipt),row['path']]
    for receipt in sorted(docs.rglob('batch_[0-9][0-9][0-9][0-9].json')):
        r = read(receipt)
        if r.get('state') == VALID and r.get('parts'):
            for row in r['members']:
                known[row['sha256'],row['bytes']] = [str(receipt),row['path']]
    return known

def inventory():
    known = previously_verified()
    deleted = read(DOC/'LOCAL_RELEASE_MANIFEST.json')['files_rows']
    rows = {r['path']:[r['sha256'],r['bytes']] for r in deleted}
    pending = {}
    for path in sorted(RUNS.rglob('*')):
        if path.is_symlink():
            raise RuntimeError('Unexpected symlink ' + str(path))
        if not path.is_file() or path.suffix in ('.pyc','.lock'):
            continue
        size = path.stat().st_size
        sha = digest(path)
        rows[str(path)] = [sha,size]
        if (sha,size) not in known:
            pending.setdefault((sha,size),str(path))
    groups = []
    group = []
    size = 0
    for (sha,n), member in pending.items():
        if group and (size + n > 64*2**20 or len(group) >= 5000):
            groups.append(group)
            group, size = [],0
        group.append(member)
        size += n
        known[sha,n] = [str(RECEIPTS/f'{len(groups):03}.json'),member]
    if group:
        groups.append(group)
    objects = {sha: known[sha,n] for sha,n in rows.values()}
    indexes = sorted({source for source,_ in objects.values()})
    refs = {p:i for i,p in enumerate(indexes)}
    data = {'schema':1,'tag':TAG,'paths':rows,'objects':{key:[refs[source],member] for key,(source,member) in objects.items()},
            'receipt_paths':indexes,'new_groups':groups,'excluded':'Python bytecode caches and run locks'}
    CATALOG.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(',',':')).encode(),compresslevel=5,mtime=0))
    old_rows = {r['path']:(r['sha256'],r['bytes']) for r in read(OLD/'INVENTORY.json')['files']}
    remaining = read(OLD/'PARTIAL_RESTORE_INDEX.json')['remaining_paths']
    missing = [p for p in remaining if list(old_rows[p]) != rows.get(p) and old_rows[p] not in known]
    save(DOC/'ARCHIVE_PLAN.json',dict(files=len(rows),logical_bytes=sum(n for _,n in rows.values()),
         objects=len(objects),new_objects=len(pending),new_source_bytes=sum(n for _,n in pending),
         new_packs=len(groups),historic_gap_paths=len(remaining),historic_versions_unavailable=missing,
         scope='Stage run files present plus prior local offload manifest. Bytecode and locks excluded.',
         catalog_sha256=digest(CATALOG)))
    return data

def api(args):
    return json.loads(subprocess.check_output([GH,'api',*args],stderr=subprocess.DEVNULL,timeout=60))

def release():
    p = subprocess.run([GH,'api',f'repos/{REPO}/releases/tags/{TAG}'],capture_output=True,timeout=60)
    if p.returncode == 0:
        return json.loads(p.stdout)
    if b'404' not in p.stderr:
        raise RuntimeError(p.stderr.decode()[:300])
    return api(['-X','POST',f'repos/{REPO}/releases','-f','tag_name='+TAG,'-f','target_commitish=main','-f','name=Stage experiment evidence and restore catalog, 2026-12-02',
                '-f','body=Content-deduplicated Stage experiment archives. The restore catalog maps original paths to verified GitHub assets.'])

def list_assets(rid):
    return api([f'repos/{REPO}/releases/{rid}/assets?per_page=100','--paginate','--slurp'])

def download_ranges(url, size, out):
    """Read fixed HTTP ranges and check the full object after ordered assembly."""
    chunk = 4*2**20
    def fetch(start):
        end = min(size,start+chunk)-1
        with DOWNLOAD_SLOTS:
            result = subprocess.check_output(['curl','-fsSL','--proto','=https',
                '--proto-redir','=https','--retry','3','--max-time','90',
                '--range',f'{start}-{end}',url],timeout=390,env=DOWNLOAD_ENV)
        assert len(result)==end-start+1
        return start,result
    with out.open('wb') as stream:
        stream.truncate(size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(fetch,start) for start in range(0,size,chunk)]
            for future in concurrent.futures.as_completed(futures):
                start,data=future.result()
                stream.seek(start)
                stream.write(data)

def post_and_readback(rid, path, out):
    sha = digest(path)
    size = path.stat().st_size
    asset = None
    for attempt in range(5):
        try:
            asset = next((a for page in list_assets(rid) for a in page if a['name']==path.name),None)
            if asset is None:
                subprocess.run([GH,'release','upload',TAG,str(path),'--repo',REPO],check=True,stdout=subprocess.DEVNULL,timeout=600)
                continue
            if asset.get('digest') != 'sha256:'+sha or asset['size'] != size:
                raise ValueError('Asset digest/size mismatch '+path.name)
            download_ranges(asset['browser_download_url'],size,out)
            if digest(out)!=sha:
                raise ValueError('Full readback mismatch '+path.name)
            return dict(asset_id=asset['id'],url=asset['browser_download_url'],sha256=sha,bytes=size)
        except (subprocess.SubprocessError, OSError):
            if attempt==4:
                raise
            time.sleep(2+attempt)
    raise RuntimeError('Asset readback pending '+path.name)

def pack(index, members, rows, rid, tmp):
    receipt = RECEIPTS/f'{index:03}.json'
    if receipt.exists():
        assert read(receipt)['state']==VALID
        return
    dest = tmp/f'pack-{index:03}.tar.zst'
    remote = tmp/f'read-{index:03}.zst'
    with dest.open('wb') as stream, subprocess.Popen(['zstd','-q','-3','-T1','-c'],stdin=subprocess.PIPE,stdout=stream) as proc:
        with tarfile.open(fileobj=proc.stdin,mode='w|',format=tarfile.GNU_FORMAT) as tar:
            for name in members:
                sha,n = rows[name]
                data = Path(name).read_bytes()
                assert len(data)==n and hashlib.sha256(data).hexdigest()==sha
                info=tarfile.TarInfo(name)
                info.size=n
                info.mode=0o644
                tar.addfile(info,io.BytesIO(data))
        proc.stdin.close()
        assert proc.wait()==0
    meta = post_and_readback(rid,dest,remote)
    seen = []
    with subprocess.Popen(['zstd','-dcq',str(remote)],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
            for entry in tar:
                assert entry.isfile() and entry.name==members[len(seen)]
                sha,n=rows[entry.name]
                assert entry.size==n and hashlib.file_digest(tar.extractfile(entry),'sha256').hexdigest()==sha
                seen.append(entry.name)
        proc.stdout.read()
        assert proc.wait()==0 and seen==members
    save(receipt,dict(state=VALID,encoding='tar.zst',members=len(seen),**meta))
    dest.unlink()
    remote.unlink()
    print('verified pack',index,'members',len(seen),'bytes',meta['bytes'],flush=True)

def upload():
    data=json.loads(gzip.decompress(CATALOG.read_bytes()))
    assert digest(CATALOG)==read(DOC/'ARCHIVE_PLAN.json')['catalog_sha256']
    rid=release()['id']
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='stage-archive-') as temp:
        tmp=Path(temp)
        groups=data['new_groups']
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures=[pool.submit(pack,i,g,data['paths'],rid,tmp) for i,g in enumerate(groups)]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        meta=post_and_readback(rid,CATALOG,tmp/'verified-index')
        assert all(read(RECEIPTS/f'{i:03}.json')['state']==VALID for i in range(len(groups)))
        save(DOC/'INDEX_REMOTE_RECEIPT.json',dict(state='FULL_INDEX_READBACK_VERIFIED',**meta))

if __name__=='__main__':
    os.umask(0o022)
    with open('/dev/shm/stage-closeout-archive.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='inventory':
            inventory()
        elif sys.argv[1]=='upload':
            upload()
        else:
            raise SystemExit('inventory or upload')

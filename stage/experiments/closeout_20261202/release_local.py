"""Release archived trajectory copies after complete backup and restore qualification."""
import gzip
import json
import os
from pathlib import Path
import time
import archive as A

PLAN = A.DOC/'SECOND_RELEASE_PLAN.json.gz'

def prepare():
    catalog=json.loads(gzip.decompress(A.CATALOG.read_bytes()))
    rows=[]
    for name,(sha,size) in catalog['paths'].items():
        path=Path(name)
        if not path.is_file() or path.is_symlink() or size < 65536:
            continue
        experiment=path.parts[2]
        if experiment.startswith(('t78','t79','t502_')):
            continue
        if not (name.endswith(('.npz','.record','.npy','.json.gz','.jsonl.gz'))):
            continue
        if any(word in path.name.lower() for word in ('model','checkpoint','actor','critic','policy')):
            continue
        assert path.stat().st_size==size and A.digest(path)==sha
        ref,member=catalog['objects'][sha]
        rows.append(dict(path=name,sha256=sha,bytes=size,receipt=catalog['receipt_paths'][ref],member=member,
                         allocated_bytes=path.stat().st_blocks*512))
    data=dict(state='PREPARED',files=rows,logical_bytes=sum(r['bytes'] for r in rows),
              allocated_bytes=sum(r['allocated_bytes'] for r in rows),epoch=time.time())
    PLAN.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    print('prepared',len(rows),data['logical_bytes'],data['allocated_bytes'],flush=True)

def release():
    assert A.read(A.DOC/'INDEX_REMOTE_RECEIPT.json')['state']=='FULL_INDEX_READBACK_VERIFIED'
    assert A.read(A.DOC/'REUSED_REMOTE_ASSETS_CHECK.json')['state']=='LIVE_ASSET_SIZE_AND_SHA_VERIFIED'
    assert A.read(A.DOC/'RESTORE_TEST_NEW.json')['state']=='RESTORE_FROM_REMOTE_PASS'
    plan=json.loads(gzip.decompress(PLAN.read_bytes()))
    receipts={}
    # Validate every selected object before deleting any local copy.
    for row in plan['files']:
        r=receipts.setdefault(row['receipt'],None)
        if r is None:
            r=A.read(row['receipt']);receipts[row['receipt']]=r
        assert r['state'] in (A.VALID,'PUBLISHED_FULL_REMOTE_READBACK_VERIFIED')
        path=Path(row['path'])
        assert path.is_file() and path.stat().st_size==row['bytes'] and A.digest(path)==row['sha256']
    done=A.DOC/'SECOND_RELEASE_DELETED.jsonl'
    with done.open('x') as stream:
        for row in plan['files']:
            path=Path(row['path'])
            assert path.is_file() and A.digest(path)==row['sha256']
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
            stream.flush()
            path.unlink()
        os.fsync(stream.fileno())
    missing=[r['path'] for r in plan['files'] if Path(r['path']).exists()]
    assert not missing
    A.save(A.DOC/'SECOND_RELEASE_RESULT.json',dict(state='COMPLETE',epoch=time.time(),
          files=len(plan['files']),logical_bytes=plan['logical_bytes'],allocated_bytes=plan['allocated_bytes'],
          plan_sha256=A.digest(PLAN),ledger_sha256=A.digest(done)))
    print('released',len(plan['files']),plan['logical_bytes'],flush=True)

if __name__=='__main__':
    import sys
    {'prepare':prepare,'release':release}[sys.argv[1]]()

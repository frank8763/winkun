"""Publish saved C/F/S qualification evidence with full byte and member checks."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/closeout_20261202'))
import archive as A

DOC=ROOT/'stage/docs/closeout_20261202/cfs_closed_loop'
OUT=ROOT/'stage/runs/t792_cfs_closed_loop'
A.TAG='stage-cfs-closed-loop-2026-12-02'


def main():
    begin=time.monotonic()
    assert A.read(OUT/'execution/audit.json')['state']=='PASS'
    files=sorted([p for p in OUT.rglob('*') if p.is_file()]+[
        p for p in DOC.iterdir() if p.is_file() and p.suffix in ('.json','.txt','.md','.log')
        and p.name not in ('sync.log','ACTUAL_SYNC_LAUNCH.json','EVIDENCE_REMOTE_RECEIPT.json')]+[
        Path(__file__),Path(__file__).with_name('cfs_closed_loop.py'),Path(__file__).with_name('resource_isolation.py'),Path(__file__).with_name('frozen_native_setup.py')])
    rows=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=A.digest(p)) for p in files]
    A.save(DOC/'EVIDENCE_MANIFEST.json',dict(files=rows,bytes=sum(r['bytes'] for r in rows)))
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='stage-cfs-backup-') as work:
        pack=Path(work)/'cfs-closed-loop.tar.gz'; downloaded=Path(work)/'verified.tar.gz'
        with pack.open('wb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as compressed:
            with tarfile.open(fileobj=compressed,mode='w|') as archive:
                for row in rows:
                    data=(ROOT/row['path']).read_bytes()
                    assert hashlib.sha256(data).hexdigest()==row['sha256']
                    info=tarfile.TarInfo(row['path']);info.size=len(data);info.mode=0o644
                    archive.addfile(info,io.BytesIO(data))
        rid=A.release()['id'];meta=A.post_and_readback(rid,pack,downloaded)
        with tarfile.open(downloaded,'r:gz') as archive:
            members=archive.getmembers()
            assert [m.name for m in members]==[r['path'] for r in rows]
            for member,row in zip(members,rows,strict=True):
                assert member.size==row['bytes']
                assert hashlib.file_digest(archive.extractfile(member),'sha256').hexdigest()==row['sha256']
        index=DOC/'RESTORE_INDEX.json'
        A.save(index,dict(archive=meta,encoding='tar.gz',files=rows))
        index_receipt=A.post_and_readback(rid,index,Path(work)/'verified-index')
        A.save(DOC/'EVIDENCE_REMOTE_RECEIPT.json',dict(state=A.VALID,archive=meta,
            restore_index=index_receipt,paths=len(rows),source_bytes=sum(r['bytes'] for r in rows),
            elapsed_s=time.monotonic()-begin,originals_deleted=0))
        print('All bytes, members and restore index verified',len(rows),flush=True)


if __name__=='__main__':
    main()

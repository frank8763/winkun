"""Publish a self-contained recovery kit, including every referenced receipt."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import archive as A


def main():
    assert A.read(A.DOC/'INDEX_REMOTE_RECEIPT.json')['state']=='FULL_INDEX_READBACK_VERIFIED'
    assert A.read(A.DOC/'SECOND_RELEASE_RESULT.json')['state']=='COMPLETE'
    catalog=json.loads(gzip.decompress(A.CATALOG.read_bytes()))
    paths=set(catalog['receipt_paths'])
    paths.update(str(p) for p in A.DOC.rglob('*') if p.is_file()
                 and p.suffix not in ('.log','.writing')
                 and p.name not in ('METADATA_REMOTE_RECEIPT.json',))
    paths.update(str(p) for p in Path(__file__).parent.glob('*.py'))
    paths.add('stage/docs/RESEARCH_STATUS.md')
    names=sorted(paths)
    members={name:[A.digest(Path(name)),Path(name).stat().st_size] for name in names}
    manifest=json.dumps(members,sort_keys=True,separators=(',',':')).encode()
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='stage-recovery-kit-') as temp:
        dest=Path(temp)/'stage-recovery-kit-20261202.tar.zst'
        remote=Path(temp)/'verified.zst'
        with dest.open('wb') as stream, subprocess.Popen(['zstd','-q','-3','-T1','-c'],stdin=subprocess.PIPE,stdout=stream) as proc:
            with tarfile.open(fileobj=proc.stdin,mode='w|',format=tarfile.GNU_FORMAT) as tar:
                for name in names+['RECOVERY_KIT_MANIFEST.json']:
                    data=manifest if name=='RECOVERY_KIT_MANIFEST.json' else Path(name).read_bytes()
                    if name in members:
                        assert [hashlib.sha256(data).hexdigest(),len(data)]==members[name]
                    info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
                    tar.addfile(info,io.BytesIO(data))
            proc.stdin.close()
            assert proc.wait()==0
        meta=A.post_and_readback(A.release()['id'],dest,remote)
        seen=[]
        with subprocess.Popen(['zstd','-dcq',str(remote)],stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
                for entry in tar:
                    assert entry.isfile()
                    data=tar.extractfile(entry).read()
                    if entry.name=='RECOVERY_KIT_MANIFEST.json':
                        assert data==manifest
                    else:
                        assert [hashlib.sha256(data).hexdigest(),len(data)]==members[entry.name]
                    seen.append(entry.name)
            proc.stdout.read()
            assert proc.wait()==0
        assert seen==names+['RECOVERY_KIT_MANIFEST.json']
        A.save(A.DOC/'METADATA_REMOTE_RECEIPT.json',dict(state=A.VALID,
               encoding='tar.zst',members=len(seen),manifest_sha256=hashlib.sha256(manifest).hexdigest(),**meta))
        print('recovery kit verified',len(seen),meta['bytes'],flush=True)


if __name__=='__main__':
    main()

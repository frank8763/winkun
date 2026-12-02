"""Restore named Stage files from the closeout catalog, verifying every byte before installation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import archive as A


def restore(names, destination):
    catalog = json.loads(gzip.decompress(A.CATALOG.read_bytes()))
    groups = {}
    restored = []
    for name in names:
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts and path.parts[:2]==('stage','runs')
        sha,size = catalog['paths'][name]
        ref,member = catalog['objects'][sha]
        target = destination/path
        if target.exists():
            assert target.is_file() and target.stat().st_size==size and A.digest(target)==sha
            restored.append(dict(path=name,sha256=sha,bytes=size,state='ALREADY_PRESENT'))
        else:
            groups.setdefault(catalog['receipt_paths'][ref],[]).append((name,member,sha,size))
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='stage-restore-') as folder:
        temp = Path(folder)
        for receipt_name, requests in groups.items():
            receipt = A.read(receipt_name)
            archive = temp/'archive'
            parts = receipt.get('parts') or [receipt]
            with archive.open('wb') as combined:
                for part in sorted(parts,key=lambda r:r.get('order',0)):
                    p = temp/'part'
                    url = part.get('asset_url') or part.get('url')
                    assert url.startswith('https://github.com/frank8763/winkun/releases/download/')
                    size=part.get('bytes',part.get('archive_bytes'))
                    sha=part.get('sha256',part.get('archive_sha256'))
                    A.download_ranges(url,size,p)
                    assert p.stat().st_size==size and A.digest(p)==sha
                    with p.open('rb') as stream:
                        shutil.copyfileobj(stream,combined)
                    p.unlink()
            assert A.digest(archive)==receipt.get('sha256',receipt.get('archive_sha256'))
            wanted = {}
            for name,member,sha,size in requests:
                wanted.setdefault(member,[]).append((name,sha,size))
            outputs = {}
            if receipt.get('encoding')=='original_file_binary_parts':
                assert len(wanted)==1
                outputs[next(iter(wanted))]=archive
            else:
                import tarfile
                decoder = None
                if receipt.get('encoding')=='tar.zst':
                    decoder=subprocess.Popen(['zstd','-dcq',str(archive)],stdout=subprocess.PIPE)
                    tar=tarfile.open(fileobj=decoder.stdout,mode='r|')
                else:
                    tar=tarfile.open(archive,mode='r|gz')
                with tar:
                    for entry in tar:
                        if entry.name not in wanted:
                            continue
                        assert entry.isfile() and entry.name not in outputs
                        p=temp/('member-'+str(len(outputs)))
                        with p.open('xb') as out:
                            shutil.copyfileobj(tar.extractfile(entry),out)
                        outputs[entry.name]=p
                if decoder:
                    decoder.stdout.read()
                    assert decoder.wait()==0
                assert set(outputs)==set(wanted),set(wanted)-set(outputs)
            for member, paths in wanted.items():
                source=outputs[member]
                for name,sha,size in paths:
                    assert source.stat().st_size==size and A.digest(source)==sha
                    target=destination/name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open('xb') as out,source.open('rb') as stream:
                        try:
                            shutil.copyfileobj(stream,out)
                        except BaseException:
                            target.unlink()
                            raise
                    assert A.digest(target)==sha
                    restored.append(dict(path=name,sha256=sha,bytes=size,state='RESTORED_VERIFIED'))
            for p in outputs.values():
                if p.exists():
                    p.unlink()
            archive.unlink(missing_ok=True)
    return restored

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+')
    parser.add_argument('--destination',type=Path,default=A.ROOT)
    args=parser.parse_args()
    print(json.dumps(restore(args.paths,args.destination),indent=2))

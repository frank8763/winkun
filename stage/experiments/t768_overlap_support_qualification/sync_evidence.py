"""Only T768 new originals; fixed transport stop, RAM archive, full readback."""
import importlib.util
import subprocess
import time
import traceback
from run import ROOT, DOC as ROOTDOC, ROOTOUT as OUT, read, service_state

DOC = ROOTDOC / 'evidence_sync'


def main():
    spec = importlib.util.spec_from_file_location('t768_completed_backup', ROOT/'stage/experiments/completed_run_sync/sync.py')
    library = importlib.util.module_from_spec(spec); spec.loader.exec_module(library)
    library.DOC = DOC; library.TAG = 'stage-t768-overlap-qualification-2026-11-30'
    def guard():
        assert time.time() < read(DOC/'AUTHORIZATION.json')['transport_stop']
        a = read(ROOTDOC/'AUTHORIZATION.json')
        assert time.time() < a['absolute_all_stop']
        registry = read(ROOTDOC/'REGISTERED.json')
        for unit in registry['exited_previous_units'] + [a['units']['main'],a['units']['audit'],a['units']['driver']]:
            s = service_state(unit)
            assert s['MainPID'] == '0' and s['ActiveState'] in ('inactive','failed')
    def inventory():
        guard(); files = []
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and not p.is_symlink() and p.suffix not in ('.pyc','.lock'):
                st = p.stat()
                files.append(dict(path=str(p.relative_to(ROOT)),bytes=st.st_size,
                                  mtime_ns=st.st_mtime_ns,sha256=library.file_sha(p),prior_verified=False))
        library.save(DOC/'INVENTORY.json',dict(epoch=time.time(),files=files,originals_deleted=0,scope='T768 only'))
        return files
    library.guard = guard; library.inventory = inventory
    request = library.request
    def retry(method,url,*args,**kwargs):
        for attempt in range(3 if method == 'GET' else 1):
            guard()
            try:return request(method,url,*args,**kwargs)
            except (OSError,TimeoutError):
                if method != 'GET' or attempt == 2:raise
                time.sleep(1+attempt)
    library.request = retry
    try:library.main()
    except BaseException:
        library.save(DOC/'FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),
                     originals_deleted=0,partial_assets_preserved=True,
                     original_fixed_stop=read(DOC/'AUTHORIZATION.json')['transport_stop']))
        raise


if __name__ == '__main__':main()

"""New T769 originals only, inherited RAM transport and full remote readback."""
import importlib.util,subprocess,time,traceback
import t769_common as C


def main():
    doc=C.DOC/'evidence_sync'
    spec=importlib.util.spec_from_file_location('t769_completed_evidence',C.ROOT/'stage/experiments/completed_run_sync/sync.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.DOC=doc;m.TAG='stage-t769-overlap-support-native-2026-11-30'
    def guard():
        assert time.time()<min(C.read(doc/'AUTHORIZATION.json')['transport_stop'],C.read(C.DOC/'AUTHORIZATION.json')['absolute_all_stop'])
        a=C.read(C.DOC/'AUTHORIZATION.json')
        C.exited(a['exited_previous_units']+[a['units'][k] for k in ['preflight','main','audit']])
    def inventory():
        guard();files=[]
        for p in sorted(C.OUT.rglob('*')):
            if p.is_file() and not p.is_symlink() and p.suffix not in ('.pyc','.lock'):
                st=p.stat();files.append(dict(path=str(p.relative_to(C.ROOT)),bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=m.file_sha(p),prior_verified=False))
        m.save(doc/'INVENTORY.json',dict(epoch=time.time(),files=files,originals_deleted=0,scope='T769 originals only'))
        return files
    m.guard=guard;m.inventory=inventory;request=m.request
    def retry(method,url,*args,**kwargs):
        for attempt in range(3 if method=='GET' else 1):
            guard()
            try:return request(method,url,*args,**kwargs)
            except (OSError,TimeoutError):
                if method!='GET' or attempt==2:raise
                time.sleep(1+attempt)
    m.request=retry
    try:m.main()
    except BaseException:
        m.save(doc/'FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_deleted=0,partial_assets_preserved=True,original_stop=C.read(doc/'AUTHORIZATION.json')['transport_stop']))
        raise


if __name__=='__main__':main()

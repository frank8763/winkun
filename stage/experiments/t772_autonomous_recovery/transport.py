"""Back up only this round. Strong per-file and index readback."""
import importlib.util
import time
import traceback

import t772_common as C


def main():
    a=C.read(C.DOC/'AUTHORIZATION.json')
    doc=C.DOC/'evidence_sync'
    source=C.ROOT/'stage/experiments/completed_run_sync/sync.py'
    spec=importlib.util.spec_from_file_location('t772_transport',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DOC=doc
    module.TAG='stage-t772-autonomous-recovery-2026-11-30'
    def guard():
        assert time.time()<C.read(doc/'AUTHORIZATION.json')['transport_stop']
        C.exited(a['prior_units']+[a['units'][key] for key in ('preflight','main','audit')])
    def inventory():
        guard()
        by_path=[]
        for path in sorted(C.OUT.rglob('*')):
            if path.is_file() and not path.is_symlink():
                stamp=path.stat()
                by_path.append(dict(path=str(path.relative_to(C.ROOT)),bytes=stamp.st_size,
                                    mtime_ns=stamp.st_mtime_ns,sha256=C.sha(path),prior_verified=False))
        assert sum(row['bytes'] for row in by_path)<=a['own_bytes']
        module.save(doc/'INVENTORY.json',dict(epoch=time.time(),files=by_path,originals_deleted=0))
        return by_path
    module.guard=guard
    module.inventory=inventory
    request=module.request
    cumulative=[0,0]
    def bounded(method,url,data=None,binary=False):
        guard()
        if isinstance(data,bytes):
            cumulative[0]+=len(data)
            assert cumulative[0]<=13*2**20
        result=request(method,url,data,binary)
        if binary:
            cumulative[1]+=len(result)
            assert cumulative[1]<=13*2**20
        return result
    module.request=bounded
    try:
        module.main()
        C.save(doc/'NETWORK_BYTES.json',dict(asset_upload_attempt_bytes=cumulative[0],
                                             full_asset_readback_bytes=cumulative[1]))
    except BaseException:
        module.save(doc/'FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),
                    originals_deleted=0,partial_assets_preserved=True,counts=cumulative))
        raise


if __name__=='__main__':
    main()

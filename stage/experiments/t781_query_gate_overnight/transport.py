"""Back up only this round. Strong per-file and index readback."""
import importlib.util
import urllib.error
import urllib.request
import time
import traceback

import t781_common as C


def main():
    a=C.read(C.DOC/'AUTHORIZATION.json')
    doc=C.DOC/'evidence_sync'
    source=C.ROOT/'stage/experiments/completed_run_sync/sync.py'
    spec=importlib.util.spec_from_file_location('t781_transport',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DOC=doc
    module.TAG='stage-t781-query-gate-overnight-2026-11-30'
    module.PART=3*2**20
    def guard():
        assert time.time()<C.read(doc/'AUTHORIZATION.json')['transport_stop']
        C.exited(a['prior_units']+[a['units'][key] for key in ('main','audit')]+[a['units'][key].replace('.service','-repaired.service') for key in ('main','audit')])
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
    real_build_opener, real_urlopen=urllib.request.build_opener, urllib.request.urlopen
    deadline=C.read(doc/'AUTHORIZATION.json')['transport_stop']

    def limit():
        remaining=deadline-time.time()
        assert remaining>0
        return min(10,remaining)

    def build_opener(*args):
        opener=real_build_opener(*args)
        raw_open=opener.open
        opener.open=lambda req,data=None,timeout=None:raw_open(req,data=data,timeout=limit())
        return opener

    urllib.request.build_opener=build_opener
    urllib.request.urlopen=lambda req,timeout:real_urlopen(req,timeout=limit())

    cumulative=[0,0]
    def bounded(method,url,data=None,binary=False):
        guard()
        if isinstance(data,bytes):
            cumulative[0]+=len(data)
            assert cumulative[0]<=3*2**20
        try:
            result=request(method,url,data,binary)
        except (OSError,urllib.error.URLError) as error:
            if isinstance(error,urllib.error.HTTPError) or method!='GET' or deadline-time.time()<8:
                raise
            result=request(method,url,data,binary)
        if isinstance(result,list):
            # The release listing can lag a completed upload. Refresh pending
            # entries by id before the shared transport validates metadata.
            for i, asset in enumerate(result):
                if isinstance(asset,dict) and asset.get('name','').startswith('batch') and not asset.get('digest'):
                    result[i]=request('GET',module.API+f'releases/assets/{asset["id"]}')
        if method=='POST' and isinstance(data,bytes) and isinstance(result,dict) and 'id' in result:
            wanted='sha256:'+module.sha(data)
            while result.get('state')!='uploaded' or result.get('size')!=len(data) or result.get('digest')!=wanted:
                guard()
                time.sleep(.65)
                result=request('GET',module.API+f'releases/assets/{result["id"]}')
        if binary:
            cumulative[1]+=len(result)
            assert cumulative[1]<=3*2**20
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

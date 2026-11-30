"""Verify the already uploaded T774 asset and publish its restore index."""
import hashlib
import importlib.util
import io
import signal
import tarfile
import time

import t774_common as C

D=C.DOC/'evidence_sync'
STOP=C.read(D/'AUTHORIZATION.json')['transport_stop']


def guard():
    assert time.time()<STOP
    a=C.read(C.DOC/'AUTHORIZATION.json')
    C.exited(a['prior_units']+[a['units'][key] for key in ('main','audit')])


def main():
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('original transport cutoff')))
    signal.setitimer(signal.ITIMER_REAL, max(.001,STOP-time.time()))
    source=C.ROOT/'stage/experiments/completed_run_sync/sync.py'
    spec=importlib.util.spec_from_file_location('t774_existing_asset_reader',source)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.guard=guard
    release=m.request('GET',m.API+'releases/tags/stage-t774-a-support-diagnosis-2026-11-30')
    assets=[a for a in release['assets'] if a['name'].startswith('batch0000-')]
    assert len(assets)==1
    a=assets[0]
    rb=m.request('GET',m.API+f'releases/assets/{a["id"]}?readback={time.time_ns()}',binary=True)
    archive_hash=hashlib.sha256(rb).hexdigest()
    assert a['state']=='uploaded' and a['size']==len(rb) and a['digest']=='sha256:'+archive_hash
    inventory=C.read(D/'INVENTORY.json')['files']
    m.verify_tar(rb,inventory)
    for row in inventory:
        path=C.ROOT/row['path']
        assert path.stat().st_size==row['bytes'] and C.sha(path)==row['sha256']
    part=dict(order=0,asset_id=a['id'],url=a['browser_download_url'],bytes=len(rb),sha256=archive_hash)
    C.save(D/'batch_0000.json',dict(state='FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED',
       batch=0,epoch=time.time(),encoding='gzip_tar_binary_parts',members=inventory,parts=[part],
       bytes=len(rb),sha256=archive_hash,url=release['html_url'],originals_deleted=0,temporary_disk_archive_bytes=0))
    C.save(D/'RESTORE_INDEX.json',dict(state='ALL_SELECTED_EVIDENCE_REMOTE_READBACK_VERIFIED',
        release=release['html_url'],inventory='INVENTORY.json',plan='PLAN.json',batches=['batch_0000.json'],aliases={},
        restore='Verify asset SHA256 before extraction, then verify each member SHA256 by path.',
        original_archive_reuploaded=False))
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=1) as tar:
        for name in ('INVENTORY.json','PLAN.json','batch_0000.json','RESTORE_INDEX.json'):
            tar.add(D/name,arcname=name,recursive=False)
    blob=buf.getvalue()
    digest=hashlib.sha256(blob).hexdigest()
    name='restore-metadata-'+digest[:16]+'.tar.gz'
    uploaded=m.request('POST',f'https://uploads.github.com/repos/frank8763/winkun/releases/{release["id"]}/assets?name='+name,blob)
    readback=m.request('GET',m.API+f'releases/assets/{uploaded["id"]}?readback={time.time_ns()}',binary=True)
    assert readback==blob
    C.save(D/'REMOTE_INDEX_RECEIPT.json',dict(state='FULL_REMOTE_INDEX_READBACK_VERIFIED',
          url=uploaded['browser_download_url'],bytes=len(blob),sha256=digest))
    C.save(D/'PROGRESS.json',dict(state='COMPLETE',batches=1,original_archive_reuploaded=False))
    print('Verified uploaded archive, both members and new restore index.',flush=True)


if __name__=='__main__':
    try:
        main()
    except BaseException:
        import traceback
        C.save(D/'RECOVERY_FAILURE.json',dict(error=traceback.format_exc()))
        raise

"""Remove only this upload's five empty failed server-side placeholders."""
import fcntl
import subprocess
import time
import archive as A


def main():
    with open('/dev/shm/stage-closeout-archive.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rid=A.release()['id']
        assets=[a for page in A.list_assets(rid) for a in page]
        selected=[]
        for i in range(37,42):
            assert not (A.RECEIPTS/f'{i:03}.json').exists()
            a=next(a for a in assets if a['name']==f'pack-{i:03}.tar.zst')
            assert a['state']=='starter' and a.get('digest') is None
            selected.append(a)
        note=A.DOC/'FAILED_UPLOAD_PLACEHOLDERS.json'
        assert not note.exists()
        A.save(note,dict(state='RECORDED_BEFORE_REMOVAL',epoch=time.time(),assets=selected,
               reason='Five HTTP 401 uploads left unusable starter assets; no verified object is removed.'))
        removed=[]
        for a in selected:
            current=A.api([f'repos/{A.REPO}/releases/assets/{a["id"]}'])
            assert current['name']==a['name'] and current['state']=='starter' and current.get('digest') is None
            subprocess.run([A.GH,'api','-X','DELETE',f'repos/{A.REPO}/releases/assets/{a["id"]}'],check=True,timeout=60)
            removed.append(a['id'])
            A.save(A.DOC/'FAILED_UPLOAD_PLACEHOLDERS_REMOVED.json',dict(asset_ids=removed,epoch=time.time()))
        print('Removed five incomplete upload placeholders; all source files retained.',flush=True)


if __name__=='__main__':
    main()

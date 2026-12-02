"""Check that every reused content asset still exists with its recorded size and digest."""
import concurrent.futures
import gzip
import json
import time
from pathlib import Path
import archive as A

catalog = json.loads(gzip.decompress(A.CATALOG.read_bytes()))
expected = {}
for name in catalog['receipt_paths']:
    if name.startswith(str(A.RECEIPTS)):
        continue
    receipt = A.read(name)
    for part in receipt.get('parts') or [receipt]:
        url = part.get('asset_url') or part.get('url')
        tag = url.split('/download/',1)[1].split('/',1)[0]
        size = part.get('bytes', part.get('archive_bytes'))
        sha = part.get('sha256', part.get('archive_sha256'))
        assert size is not None and sha
        expected.setdefault(tag, {})[part['asset_id']] = (size, sha)

def check(item):
    tag, wanted = item
    release = A.api([f'repos/{A.REPO}/releases/tags/{tag}'])
    assets = {r['id']:r for page in A.list_assets(release['id']) for r in page}
    for key,(size,sha) in wanted.items():
        a = assets[key]
        assert a['state']=='uploaded' and a['size']==size
        assert a.get('digest')=='sha256:'+sha, (tag,key,'remote_digest')
    return dict(tag=tag, assets=len(wanted), bytes=sum(n for n,_ in wanted.values()))

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(check,expected.items()))
A.save(A.DOC/'REUSED_REMOTE_ASSETS_CHECK.json',dict(state='LIVE_ASSET_SIZE_AND_SHA_VERIFIED',epoch=time.time(),
    assets=sum(r['assets'] for r in results), releases=results,
    basis='Prior full byte/member readback receipts plus current API asset size and SHA. Prior bytes not downloaded again.'))
print('all reused assets verified',sum(r['assets'] for r in results),flush=True)

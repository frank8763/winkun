"""One-shot migration of three closed Stage trajectory groups to verified cold storage."""
import gzip, json, os, re, shutil, sys, time
from pathlib import Path
import archive as a

D = a.DOC
GROUPS = {'t959_paired': ('test', 384), 't968_pair': ('measure', 2048), 't969_scale': ('measure', 2048)}

def receipt_check():
    files = [D/n for n in ('PLAN.json', 'INDEX.json', 'REMOTE.json', 'README.md')]
    files += [Path(__file__).resolve(), Path(a.__file__).resolve(), *sorted((D/'receipts').glob('*.json'))]
    commit = a.exact_git(files)
    plan, index, remote = [a.ctl.load(p) for p in files[:3]]
    assert index['plan_sha'] == a.sha(files[0])
    assert plan['tag'] == remote['tag'] == index['tag'] == a.TAG
    assert plan['cold_candidates'] == list(GROUPS)
    tok = a.token()
    rel = a.net('releases/tags/'+a.TAG, tok)
    assets = {x['id']: x for x in rel['assets']}
    assert rel['prerelease'] and not rel['draft']
    def check_asset(r):
        z = assets[r['asset_id']]
        assert z['state']=='uploaded' and z['name']==r['name']
        assert z['browser_download_url']==r['url'] and z['size']==r['bytes']
        assert z['digest']=='sha256:'+r['sha256']
    root = remote['index']
    check_asset(root)
    data = a.net('releases/assets/'+str(root['asset_id']),tok,True)
    assert a.digest(data)==root['sha256'] and json.loads(gzip.decompress(data))==dict(plan=plan,index=index)
    assert len(plan['batches']) == len(index['assets']) == 49
    selected = {k: [] for k in GROUPS}
    for i, (b,r) in enumerate(zip(plan['batches'],index['assets'],strict=True)):
        assert a.ctl.load(D/'receipts'/('%03d.json'%i)) == r
        assert r['plan_sha'] == a.digest(json.dumps(b,sort_keys=True).encode())
        assert r['asset']['verified']=='download_sha256_and_members'
        check_asset(r['asset'])
        assert len(b['rows']) == r['members'] and sum(x['bytes'] for x in b['rows']) == r['original_bytes']
        if b['group']=='offline':
            a.verify_rows(b['rows'])
            continue
        selected[b['group']].extend(b['rows'])
    return selected,commit,root['sha256']

def inspect(selected):
    protected = (a.ROOT/'stage/manifests/current_working_set_20261107.json').read_text()
    files = [p for p in a.RUN.glob('t13*/SHA256.txt') if p.parent.name[:5]>='t1315']
    for file in files:
        protected += file.read_text()
    tracked = a.existing()
    rows = []
    for k,(area,count) in GROUPS.items():
        assert k not in protected
        d = a.RUN/k
        proof = a.ctl.load(d/'LOCAL_READBACK.json')
        assert proof['state']=='LOCAL_SHA256_READBACK_PASS'
        pins = {v['path']:(v['sha256'],v['bytes']) for v in proof['members']}
        assert len(selected[k]) == count
        for r in selected[k]:
            s = r['path']
            p = a.ROOT/s
            pattern = r'slot\d+/\d+/' + (r'(geometry\.npy|physics\.f64)' if k=='t959_paired' else r'(geometry\.npy|pose\.f64)')
            assert re.fullmatch(pattern, p.relative_to(d/area).as_posix())
            assert s not in tracked and pins[s]==(r['sha256'],r['bytes'])
            assert not p.is_symlink() and p.stat().st_nlink==1
            rows.append(r)
    assert len({r['path'] for r in rows}) == len(rows) == 4480
    a.verify_rows(rows)
    return rows

if __name__=='__main__':
    if sys.argv[1:]!=['verified-cold-transfer']:raise SystemExit('explicit transfer required')
    _check = a.check
    def wait_for_admin():
        stop = time.monotonic() + 240
        while True:
            try:return _check()
            except RuntimeError as e:
                if str(e) != 'maintenance CPU busy' or time.monotonic() >= stop:raise
                time.sleep(4)
    a.check = wait_for_admin
    with a.ctl.locked():
        a.ready()
        assert not (D/'TRANSFER_START.json').exists() and not (D/'TRANSFER.json').exists()
        selected,commit,index_sha=receipt_check()
        rows=inspect(selected)
        summary=dict(commit=commit,remote_index_sha256=index_sha,plan_sha256=a.sha(D/'PLAN.json'),
                     count=len(rows),logical_bytes=sum(r['bytes'] for r in rows),
                     allocated_bytes=sum((a.ROOT/r['path']).stat().st_blocks*512 for r in rows),
                     free_before=shutil.disk_usage(a.ROOT).free,started_ns=time.time_ns(),
                     groups={g:len(v) for g,v in selected.items()})
        a.save(D/'TRANSFER_START.json',summary)
        done=0
        for r in rows:
            if done%32==0:a.check()
            p=a.ROOT/r['path']
            assert a.safe_row(p)==r and p.stat().st_nlink==1
            p.unlink()
            done+=1
        assert all(not (a.ROOT/r['path']).exists() for r in rows)
        a.ready()
        summary.update(finished_ns=time.time_ns(),removed=done,free_after=shutil.disk_usage(a.ROOT).free,
                       state='REMOTE_INDEX_AND_ALL_ASSETS_VERIFIED_LOCAL_HISTORICAL_COPIES_RELEASED')
        a.save(D/'TRANSFER.json',summary)
        print(json.dumps(summary,sort_keys=True))

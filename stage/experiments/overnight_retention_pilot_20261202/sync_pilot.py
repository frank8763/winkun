"""Publish and cold-read the bounded overnight retention pilot evidence."""
from pathlib import Path
import hashlib, io, json, subprocess, tarfile, tempfile, time

ROOT = Path(__file__).resolve().parents[3]
REPO = 'frank8763/winkun'
TAG = 'stage-overnight-retention-pilot-2026-12-03'
RUN = ROOT / 'stage/runs/overnight_retention_pilot_20261202'
EXP = ROOT / 'stage/experiments/overnight_retention_pilot_20261202'
DOC = ROOT / 'stage/docs/closeout_20261202/overnight_retention_pilot'
GH = ROOT.parent / 'outputs/stage_migration/tools/gh'
RECEIPT = DOC / 'PILOT_REMOTE_RECEIPT.json'
INDEX = DOC / 'PILOT_RESTORE_INDEX.json'

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def run(*args, **kwargs):
    return subprocess.run([str(GH), *args], check=True, text=True,
                          capture_output=True, **kwargs)

def download_ranges(url, destination, expected_bytes):
    """Read a GitHub release asset in bounded HTTP ranges and verify lengths."""
    chunk = 1 << 20
    with destination.open('wb') as out:
        start = 0
        while start < expected_bytes:
            end = min(expected_bytes - 1, start + chunk - 1)
            response = subprocess.run([
                'curl', '-fsSL', '--proto', '=https', '--proto-redir', '=https',
                '--retry', '4', '--connect-timeout', '20', '--max-time', '90',
                '--range', f'{start}-{end}', url,
            ], capture_output=True)
            expected = end - start + 1
            if response.returncode != 0 or len(response.stdout) != expected:
                raise RuntimeError(
                    f'asset range {start}-{end} returned {len(response.stdout)} '
                    f'bytes with exit {response.returncode}')
            out.write(response.stdout)
            start = end + 1

def members():
    paths = []
    for base in (RUN, EXP, DOC):
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.name.endswith('.writing'):
                continue
            rel = p.relative_to(ROOT)
            if rel.parts[-1] in {'PILOT_REMOTE_RECEIPT.json', 'PILOT_RESTORE_INDEX.json'}:
                continue
            paths.append(rel)
    return paths

def main():
    rows = []
    for rel in members():
        p = ROOT / rel
        rows.append({'path': str(rel), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    manifest = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    manifest_sha = sha_bytes(manifest)
    archive_name = f'overnight-retention-pilot-{manifest_sha[:12]}.tar.zst'
    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='stage-pilot-sync-') as td:
        td = Path(td)
        archive = td / archive_name
        with archive.open('wb') as out:
            proc = subprocess.Popen(['zstd', '-q', '-3', '-T1', '-c'], stdin=subprocess.PIPE, stdout=out)
            with tarfile.open(fileobj=proc.stdin, mode='w|', format=tarfile.GNU_FORMAT) as tar:
                for row in rows:
                    data = (ROOT / row['path']).read_bytes()
                    assert len(data) == row['bytes'] and sha_bytes(data) == row['sha256']
                    info = tarfile.TarInfo(row['path']); info.size = len(data); info.mode = 0o644
                    tar.addfile(info, io.BytesIO(data))
                info = tarfile.TarInfo('PILOT_RESTORE_MANIFEST.json'); info.size = len(manifest); info.mode = 0o644
                tar.addfile(info, io.BytesIO(manifest))
            proc.stdin.close(); assert proc.wait() == 0
        rel = subprocess.run([str(GH), 'api', f'repos/{REPO}/releases/tags/{TAG}'], capture_output=True, text=True)
        if rel.returncode == 0:
            release = json.loads(rel.stdout)
        else:
            release = json.loads(run('api', '-X', 'POST', f'repos/{REPO}/releases',
                '-f', f'tag_name={TAG}', '-f', 'target_commitish=main',
                '-f', 'name=Overnight retention pilot evidence, 2026-12-03',
                '-f', 'body=Content-addressed evidence for the bounded W/C/G retention pilot.').stdout)
        upload = subprocess.run([str(GH), 'release', 'upload', TAG, str(archive), '--repo', REPO,
                                 '--clobber'], capture_output=True, text=True)
        assert upload.returncode == 0, upload.stderr
        assets = json.loads(run('api', f'repos/{REPO}/releases/{release["id"]}/assets?per_page=100').stdout)
        asset = next(a for a in assets if a['name'] == archive_name)
        expected_sha = sha(archive); expected_bytes = archive.stat().st_size
        assert asset['size'] == expected_bytes
        if asset.get('digest'):
            assert asset['digest'] == 'sha256:' + expected_sha
        readback = td / 'readback.tar.zst'
        download_ranges(asset['browser_download_url'], readback, expected_bytes)
        assert readback.stat().st_size == expected_bytes and sha(readback) == expected_sha
        with subprocess.Popen(['zstd', '-dcq', str(readback)], stdout=subprocess.PIPE) as proc:
            seen = []
            with tarfile.open(fileobj=proc.stdout, mode='r|') as tar:
                for entry in tar:
                    data = tar.extractfile(entry).read()
                    if entry.name == 'PILOT_RESTORE_MANIFEST.json':
                        assert data == manifest
                    else:
                        row = next(r for r in rows if r['path'] == entry.name)
                        assert len(data) == row['bytes'] and sha_bytes(data) == row['sha256']
                        seen.append(entry.name)
            proc.stdout.read(); assert proc.wait() == 0 and seen == [r['path'] for r in rows]
        DOC.mkdir(parents=True, exist_ok=True)
        INDEX.write_text(json.dumps({'state': 'FULL_MEMBER_SHA_READBACK_VERIFIED',
            'manifest_sha256': manifest_sha, 'members': rows, 'archive': archive_name}, indent=2) + '\n')
        RECEIPT.write_text(json.dumps({'state': 'FULL_MEMBER_SHA_READBACK_VERIFIED', 'tag': TAG,
            'asset_id': asset['id'], 'asset_name': archive_name, 'archive_bytes': expected_bytes,
            'archive_sha256': expected_sha, 'members': len(rows), 'manifest_sha256': manifest_sha,
            'browser_download_url': asset['browser_download_url'], 'verified_epoch': time.time()}, indent=2) + '\n')
        print(json.dumps({'state': 'FULL_MEMBER_SHA_READBACK_VERIFIED', 'members': len(rows),
                          'archive_bytes': expected_bytes, 'tag': TAG}, indent=2))

if __name__ == '__main__':
    main()

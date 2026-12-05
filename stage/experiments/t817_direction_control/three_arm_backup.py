"""Archive one exited Stage block in bounded, deterministic Release assets."""

import gzip
import io
import json
import sys
import tarfile
import time
import urllib.error
from http.client import HTTPException

from g_seed0_pressure import ROOT

sys.path.insert(0, str(ROOT / "stage/experiments/completed_run_sync"))
import sync


TAG = "stage-t817-direction-control-2026-12-05"
CHUNK_BYTES = 8 * 2**20
RECEIPT_STATE = "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"


def pack(rows):
    archive = io.BytesIO()
    with gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as stream:
            for row in rows:
                data = (ROOT / row["path"]).read_bytes()
                assert len(data) == row["bytes"] and sync.sha(data) == row["sha256"]
                member = tarfile.TarInfo(row["path"])
                member.size = len(data)
                stream.addfile(member, io.BytesIO(data))
    payload = archive.getvalue()
    assert len(payload) < 16 * 2**20
    return payload


def inventory(files, allowance):
    rows = []
    for path in sorted(set(files)):
        assert path.is_file() and not path.is_symlink()
        size = path.stat().st_size
        assert size <= CHUNK_BYTES
        rows.append(dict(path=str(path.relative_to(ROOT)), bytes=size, sha256=sync.file_sha(path)))
    assert rows and sum(row["bytes"] for row in rows) <= allowance
    return rows


def batches(rows):
    chunk, size = [], 0
    for row in rows:
        if size + row["bytes"] > CHUNK_BYTES:
            yield chunk
            chunk, size = [], 0
        chunk.append(row)
        size += row["bytes"]
    if chunk:
        yield chunk


def archive(label, doc, files, allowance, deadline):
    receipt_file = doc / "BACKUP_READBACK_RECEIPT.json"
    if receipt_file.exists():
        receipt = sync.read(receipt_file)
        assert receipt["state"] == RECEIPT_STATE
        assert inventory(files, allowance) == sync.read(doc/"RESTORE_INDEX.json")["members"]
        return receipt

    def guard():
        if time.time() >= deadline:
            raise TimeoutError("Fixed Release transport deadline")

    def retry(action):
        delay = 1
        while True:
            guard()
            try:
                return action()
            except urllib.error.HTTPError as exc:
                if exc.code not in (408, 422, 429, 500, 502, 503, 504):
                    raise
                error = f"HTTP {exc.code}"
            except (urllib.error.URLError, HTTPException, OSError) as exc:
                error = type(exc).__name__
            with (doc/"TRANSPORT_RETRIES.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(epoch=time.time(), error=error))+"\n")
            time.sleep(min(delay, max(0, deadline-time.time())))
            delay = min(8, 2*delay)

    started = time.monotonic()
    sync.guard = guard
    release = retry(lambda: sync.request("GET", sync.API + "releases/tags/" + TAG))
    asset_root = sync.API + f"releases/{release['id']}/assets"
    upload = f"https://uploads.github.com/repos/frank8763/winkun/releases/{release['id']}/assets?name="

    def find_remote(name):
        page = 1
        while True:
            assets = sync.request("GET", f"{asset_root}?per_page=100&page={page}")
            matches = [asset for asset in assets if asset["name"] == name]
            assert len(matches) <= 1
            if matches:
                return matches[0]
            if len(assets) < 100:
                return None
            page += 1

    def replicate(name, payload, verify):
        expected = sync.sha(payload)

        def upload_or_find():
            asset = find_remote(name)
            if asset is None:
                asset = sync.request("POST", upload+name, payload)
            assert asset["state"] == "uploaded" and asset["size"] == len(payload)
            return asset

        persisted = doc / (name+".verified.json")
        if persisted.exists():
            asset = sync.read(persisted)
            assert asset["sha256"] == expected and asset["bytes"] == len(payload)
            return asset
        asset = retry(upload_or_find)
        url = sync.API + f"releases/assets/{asset['id']}"
        downloaded = retry(lambda: sync.request("GET", url, binary=True))
        assert len(downloaded) == len(payload) and sync.sha(downloaded) == expected
        verify(downloaded)
        verified = dict(asset_id=asset["id"], name=name, url=asset["browser_download_url"],
                        bytes=len(payload), sha256=expected)
        sync.save(persisted, verified)
        return verified

    rows = inventory(files, allowance)
    assets = []
    for index, chunk in enumerate(batches(rows), 1):
        guard()
        payload = pack(chunk)
        name = f"t817-night-{label}-{index:02d}-{sync.sha(payload)[:16]}.tar.gz"
        record = replicate(name, payload, lambda data: sync.verify_tar(data, chunk))
        assets.append(dict(record, members=[row["path"] for row in chunk]))

    index = dict(release_tag=TAG, label=label, archives=assets, members=rows, originals_deleted=0)
    index_file = doc/"RESTORE_INDEX.json"
    sync.save(index_file, index)
    index_bytes = index_file.read_bytes()
    index_name = f"t817-night-{label}-{sync.sha(index_bytes)[:16]}-restore.json"

    def verify_index(downloaded):
        assert json.loads(downloaded) == index

    index_asset = replicate(index_name, index_bytes, verify_index)
    guard()
    receipt = dict(state=RECEIPT_STATE, archives=assets, restore_index=index_asset,
                   members=len(rows), original_bytes=sum(row["bytes"] for row in rows),
                   originals_deleted=0, transport_elapsed_seconds=time.monotonic()-started)
    sync.save(receipt_file, receipt)
    return receipt

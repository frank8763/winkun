"""Back up the completed initialization comparison and read back every member."""

import hashlib
import io
import json
import sys
import tarfile
import time

from g_pressure_initialization import DOC, ROOT, RUN


TAG = "stage-t817-direction-control-2026-12-05"


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    sys.path.insert(0, str(ROOT / "stage/experiments/completed_run_sync"))
    import sync

    auth = json.loads((DOC / "AUTHORIZATION.json").read_text())
    end = min(auth["outer_stop"], time.time() + auth["transport_limit_s"])

    def guard():
        assert time.time() < end

    sync.guard = guard
    started = time.monotonic()
    folders = [RUN]
    if RUN.name.endswith("_lock_repair"):
        folders.insert(0, RUN.with_name("g_pressure_initialization"))
    content = {str(path.relative_to(ROOT)): path.read_bytes() for folder in folders
               for path in sorted(folder.rglob("*")) if path.is_file()}
    assert content and sum(map(len, content.values())) <= auth["run_bytes_max"]
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as stream:
        for name, data in content.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
    payload = archive.getvalue()
    release = sync.request("GET", sync.API + "releases/tags/" + TAG)
    upload = ("https://uploads.github.com/repos/frank8763/winkun/releases/"
              f"{release['id']}/assets?name=")
    stem = f"t817-g-initialization-{sha(payload)[:12]}"

    def upload_readback(name, data):
        asset = sync.request("POST", upload + name, data)
        downloaded = sync.request("GET", sync.API + f"releases/assets/{asset['id']}", binary=True)
        assert downloaded == data
        return downloaded, dict(asset_id=asset["id"], name=name, url=asset["browser_download_url"],
                                bytes=len(data), sha256=sha(data))

    downloaded, asset = upload_readback(stem + ".tar.gz", payload)
    with tarfile.open(fileobj=io.BytesIO(downloaded), mode="r:gz") as stream:
        assert stream.getnames() == list(content)
        for member in stream:
            assert sha(stream.extractfile(member).read()) == sha(content[member.name])
    index = dict(tag=TAG, archive=asset, members=[
        dict(path=name, bytes=len(data), sha256=sha(data)) for name, data in content.items()])
    index_bytes = encode(index)
    (DOC / "RESTORE_INDEX.json").write_bytes(index_bytes)
    _, index_asset = upload_readback(stem + "-restore.json", index_bytes)
    receipt = dict(state="FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED", archive=asset,
                   restore_index=index_asset, members=len(content), originals_deleted=0,
                   transport_elapsed_seconds=time.monotonic()-started)
    (DOC / "BACKUP_READBACK_RECEIPT.json").write_bytes(encode(receipt))


if __name__ == "__main__":
    main()

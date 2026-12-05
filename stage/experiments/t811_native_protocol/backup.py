"""Release backup and complete member readback for T811."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t811_native_protocol"
RUN = ROOT / "stage/runs/t811_native_protocol"
SCRIPT = ROOT / "stage/experiments/t811_native_protocol"
GH = ROOT.parent / "outputs/stage_migration/tools/gh"
REPO = "frank8763/winkun"
TAG = "stage-t811-native-mechanism-pilot-2026-12-05"
EXCLUDED = {"BACKUP_MANIFEST.json", "BACKUP_REMOTE_RECEIPT.json", "BACKUP_READBACK_RECEIPT.json"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    paths = []
    for base in (DOC, RUN, SCRIPT):
        if base.exists():
            paths.extend(p for p in sorted(base.rglob("*")) if p.is_file() and p.name not in EXCLUDED and not p.name.endswith(".writing"))
    paths = list(dict.fromkeys(paths))
    rows = [{"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)} for path in paths]
    manifest = {"schema": 1, "tag": TAG, "members": rows, "source_bytes": sum(row["bytes"] for row in rows)}
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    name = f"t811-native-mechanism-pilot-20261205-{manifest_sha[:12]}.tar.zst"
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        archive = Path(temp) / name
        with archive.open("wb") as raw:
            proc = subprocess.Popen(["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=raw)
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
                for row in rows:
                    data = (ROOT / row["path"]).read_bytes()
                    assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]
                    info = tarfile.TarInfo(row["path"]); info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                info = tarfile.TarInfo("BACKUP_MANIFEST.json"); info.size = len(manifest_bytes)
                tar.addfile(info, io.BytesIO(manifest_bytes))
            proc.stdin.close(); assert proc.wait() == 0
        digest = sha(archive)
        release = subprocess.run([str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"], capture_output=True, text=True)
        if release.returncode:
            created = subprocess.run([str(GH), "api", "-X", "POST", f"repos/{REPO}/releases", "-f", f"tag_name={TAG}", "-f", "target_commitish=main", "-f", "name=T811 native mechanism pilot, 2026-12-05", "-f", "body=Bounded T811 native mechanism pilot with cap overrun retained."], capture_output=True, text=True)
            if created.returncode:
                raise RuntimeError(created.stderr or created.stdout)
        upload = subprocess.run([str(GH), "release", "upload", TAG, str(archive), "--repo", REPO], capture_output=True, text=True)
        if upload.returncode:
            raise RuntimeError(upload.stderr or upload.stdout)
        release = json.loads(subprocess.check_output([str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"], text=True))
        asset = next(item for item in release["assets"] if item["name"] == name)
        assert asset["size"] == archive.stat().st_size and asset.get("digest") == "sha256:" + digest
        readback = Path(temp) / "readback.tar.zst"
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "8", "--max-time", "90", "--range", f"0-{archive.stat().st_size - 1}", "-o", str(readback), asset["browser_download_url"]], check=True)
        assert sha(readback) == digest
        seen = []
        with subprocess.Popen(["zstd", "-dcq", str(readback)], stdout=subprocess.PIPE) as decoder:
            with tarfile.open(fileobj=decoder.stdout, mode="r|") as tar:
                for member in tar:
                    data = tar.extractfile(member).read()
                    if member.name == "BACKUP_MANIFEST.json":
                        assert data == manifest_bytes
                    else:
                        row = next(item for item in rows if item["path"] == member.name)
                        assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]
                        seen.append(member.name)
            assert decoder.wait() == 0 and seen == [row["path"] for row in rows]
        receipt = {"state": "FULL_MEMBER_SHA_READBACK_VERIFIED", "tag": TAG, "asset_id": asset["id"], "asset_name": name, "archive_sha256": digest, "archive_bytes": archive.stat().st_size, "members": len(rows), "source_bytes": manifest["source_bytes"], "manifest_sha256": manifest_sha, "verified_epoch": time.time()}
    (DOC / "BACKUP_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (DOC / "BACKUP_REMOTE_RECEIPT.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    (DOC / "BACKUP_READBACK_RECEIPT.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

"""Bounded Release backup for the C* stress panel."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_stress_20261204"
RUNS = [ROOT / "stage/runs/retention_memory_cstar_stress_20261204",
        ROOT / "stage/runs/retention_memory_cstar_stress_20261204_retry2",
        ROOT / "stage/runs/retention_memory_cstar_stress_20261204_retry3"]
SCRIPT_ROOT = ROOT / "stage/experiments/retention_memory"
GH = ROOT.parent / "outputs/stage_migration/tools/gh"
REPO = "frank8763/winkun"
TAG = "stage-retention-memory-cstar-stress-2026-12-04"
EXCLUDED = {"BACKUP_MANIFEST.json", "BACKUP_REMOTE_RECEIPT.json", "BACKUP_READBACK_RECEIPT.json"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def members():
    paths = []
    for base in [DOC, *RUNS, SCRIPT_ROOT]:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name in EXCLUDED or path.name.endswith(".writing"):
                continue
            if "t741_stochastic_recovery/extension.tmp" in str(path):
                continue
            if path.stat().st_size > 32 * 2**20:
                raise RuntimeError(f"member exceeds archive slot: {path}")
            paths.append(path)
    return list(dict.fromkeys(paths))


def main():
    rows = [{"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)}
            for path in members()]
    manifest = {"schema": 1, "tag": TAG, "members": rows,
                "source_bytes": sum(row["bytes"] for row in rows),
                "runs": [str(path.relative_to(ROOT)) for path in RUNS]}
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    archive_name = f"retention-memory-cstar-stress-20261204-{manifest_sha[:12]}.tar.zst"
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        archive = Path(tmp) / archive_name
        with archive.open("wb") as raw:
            process = subprocess.Popen(["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=raw)
            with tarfile.open(fileobj=process.stdin, mode="w|") as tar:
                for row in rows:
                    data = (ROOT / row["path"]).read_bytes()
                    assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]
                    info = tarfile.TarInfo(row["path"]); info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                info = tarfile.TarInfo("BACKUP_MANIFEST.json"); info.size = len(manifest_bytes)
                tar.addfile(info, io.BytesIO(manifest_bytes))
            process.stdin.close(); assert process.wait() == 0
        archive_sha = sha(archive)
        release = subprocess.run([str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"], capture_output=True, text=True)
        if release.returncode:
            create = subprocess.run([str(GH), "api", "-X", "POST", f"repos/{REPO}/releases",
                                     "-f", f"tag_name={TAG}", "-f", "target_commitish=main",
                                     "-f", "name=Cstar retention stress panel, 2026-12-04",
                                     "-f", "body=Bounded U/G/Cstar retention stress panel with two seeds."],
                                    capture_output=True, text=True)
            if create.returncode:
                raise RuntimeError(create.stderr or create.stdout)
        upload = subprocess.run([str(GH), "release", "upload", TAG, str(archive), "--repo", REPO],
                                capture_output=True, text=True)
        if upload.returncode:
            raise RuntimeError(upload.stderr or upload.stdout)
        release = json.loads(subprocess.check_output([str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"], text=True))
        asset = next(asset for asset in release["assets"] if asset["name"] == archive_name)
        assert asset["size"] == archive.stat().st_size and asset.get("digest") == "sha256:" + archive_sha
        readback = Path(tmp) / "readback.tar.zst"
        try:
            subprocess.run(["curl", "-fsSL", "--retry", "1", "--connect-timeout", "8", "--max-time", "35",
                            "--range", f"0-{archive.stat().st_size - 1}", "-o", str(readback),
                            asset["browser_download_url"]], check=True)
            assert sha(readback) == archive_sha
            seen = []
            with subprocess.Popen(["zstd", "-dcq", str(readback)], stdout=subprocess.PIPE) as decoder:
                with tarfile.open(fileobj=decoder.stdout, mode="r|") as tar:
                    for member in tar:
                        data = tar.extractfile(member).read()
                        if member.name == "BACKUP_MANIFEST.json":
                            assert data == manifest_bytes
                        else:
                            row = next(row for row in rows if row["path"] == member.name)
                            assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]
                            seen.append(member.name)
                assert decoder.wait() == 0 and seen == [row["path"] for row in rows]
            receipt = {"state": "FULL_MEMBER_SHA_READBACK_VERIFIED", "tag": TAG, "asset_id": asset["id"],
                       "asset_name": archive_name, "archive_sha256": archive_sha, "archive_bytes": archive.stat().st_size,
                       "members": len(rows), "source_bytes": manifest["source_bytes"], "manifest_sha256": manifest_sha,
                       "verified_epoch": time.time()}
        except Exception as exc:
            receipt = {"state": "UPLOADED_READBACK_PENDING", "tag": TAG, "asset_id": asset["id"],
                       "asset_name": archive_name, "archive_sha256": archive_sha, "archive_bytes": archive.stat().st_size,
                       "members": len(rows), "source_bytes": manifest["source_bytes"], "manifest_sha256": manifest_sha,
                       "failure": repr(exc), "verified_epoch": time.time()}
    (DOC / "BACKUP_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (DOC / "BACKUP_REMOTE_RECEIPT.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    (DOC / "BACKUP_READBACK_RECEIPT.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

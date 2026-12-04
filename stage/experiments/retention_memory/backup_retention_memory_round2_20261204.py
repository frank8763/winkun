"""RAM bounded content addressed backup for retention-memory round2."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_trial"
RUN = ROOT / "stage/runs/retention_memory_trial_20261204"
GH = ROOT.parent / "outputs/stage_migration/tools/gh"
REPO = "frank8763/winkun"
TAG = "stage-retention-memory-round2-2026-12-04"
EXCLUDED = {"BACKUP_MANIFEST.json", "BACKUP_REMOTE_RECEIPT.json", "BACKUP_READBACK_RECEIPT.json",
            "BACKUP_MANIFEST_ROUND2.json", "BACKUP_REMOTE_RECEIPT_ROUND2.json",
            "BACKUP_READBACK_RECEIPT_ROUND2.json"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files():
    out = []
    roots = [DOC, RUN, ROOT / "stage/experiments/retention_memory"]
    for base in roots:
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name in EXCLUDED or path.name.endswith(".writing"):
                continue
            if "t741_stochastic_recovery/extension.tmp" in str(path):
                continue
            out.append(path)
    return list(dict.fromkeys(out))


def main():
    rows = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)}
            for p in files()]
    manifest = {"schema": 1, "tag": TAG, "members": rows,
                "source_bytes": sum(r["bytes"] for r in rows)}
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    name = f"retention-memory-round2-20261204-{manifest_sha[:12]}.tar.zst"
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        tmp = Path(tmp)
        archive = tmp / name
        raw = archive.open("wb")
        proc = subprocess.Popen(["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=raw)
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
            for row in rows:
                data = (ROOT / row["path"]).read_bytes()
                assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]
                info = tarfile.TarInfo(row["path"]); info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            info = tarfile.TarInfo("BACKUP_MANIFEST_ROUND2.json"); info.size = len(manifest_bytes)
            tar.addfile(info, io.BytesIO(manifest_bytes))
        proc.stdin.close(); assert proc.wait() == 0; raw.close()
        archive_sha = sha(archive)
        rel = subprocess.run([str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"], capture_output=True, text=True)
        if rel.returncode:
            subprocess.run([str(GH), "api", "-X", "POST", f"repos/{REPO}/releases",
                            "-f", f"tag_name={TAG}", "-f", "target_commitish=main",
                            "-f", "name=Retention memory round2, 2026-12-04",
                            "-f", "body=U/G/C retention panel round2 with independent audit."],
                           check=True, capture_output=True, text=True)
        subprocess.run([str(GH), "release", "upload", TAG, str(archive), "--repo", REPO],
                       check=True, capture_output=True, text=True)
        rel = json.loads(subprocess.check_output([str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"], text=True))
        asset = next(a for a in rel["assets"] if a["name"] == name)
        assert asset["size"] == archive.stat().st_size and asset.get("digest") == "sha256:" + archive_sha
        readback = tmp / "readback.tar.zst"
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--range", f"0-{archive.stat().st_size-1}",
                        "-o", str(readback), asset["browser_download_url"]], check=True)
        assert sha(readback) == archive_sha
        with subprocess.Popen(["zstd", "-dcq", str(readback)], stdout=subprocess.PIPE) as dec:
            with tarfile.open(fileobj=dec.stdout, mode="r|") as tar:
                seen = []
                for member in tar:
                    data = tar.extractfile(member).read()
                    if member.name == "BACKUP_MANIFEST_ROUND2.json":
                        assert data == manifest_bytes
                    else:
                        row = next(r for r in rows if r["path"] == member.name)
                        assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]
                        seen.append(member.name)
            assert dec.wait() == 0 and seen == [r["path"] for r in rows]
        receipt = {"state": "FULL_MEMBER_SHA_READBACK_VERIFIED", "tag": TAG,
                   "asset_id": asset["id"], "asset_name": name, "archive_sha256": archive_sha,
                   "archive_bytes": archive.stat().st_size, "members": len(rows),
                   "source_bytes": manifest["source_bytes"], "manifest_sha256": manifest_sha,
                   "verified_epoch": time.time()}
    (DOC / "BACKUP_MANIFEST_ROUND2.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (DOC / "BACKUP_REMOTE_RECEIPT_ROUND2.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    (DOC / "BACKUP_READBACK_RECEIPT_ROUND2.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

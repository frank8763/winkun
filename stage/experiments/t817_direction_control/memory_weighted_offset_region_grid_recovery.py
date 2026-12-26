"""Recover the fixed screen by splitting its output below the per-file limit."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_offset_region_grid as original

cycle, volume = original.cycle, original.volume
ENTRY = Path(__file__).resolve()
DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = cycle.RUN / DOC.name
ROWS_PER_FILE = 1024


def solve(auth, role):
    with patch.object(original, "RUN", RUN):
        result = original.solve(auth, role)
    cells = result.pop("cells")
    work = RUN / role
    work.mkdir()
    parts = []
    assert len(cells) == 9792
    for offset in range(0, len(cells), ROWS_PER_FILE):
        rows = cells[offset:offset + ROWS_PER_FILE]
        path = work / f"cells_{offset // ROWS_PER_FILE:02}.json"
        payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        assert len(payload) <= auth["max_file_bytes"]
        with path.open("xb") as stream:
            stream.write(payload)
        parts.append(dict(name=path.name, sha256=cycle.file_sha(path), rows=len(rows)))
    result["parts"] = parts
    return result


def register():
    status = cycle.verified_close(original.DOC)
    assert status["state"] == "INCOMPLETE" and not status["native_physics_steps"]
    original_auth = original.DOC / "AUTHORIZATION.json"
    template = cycle.read(original_auth)
    keys = ("geometry", "topology", "envelope", "height_domain", "evaluation_ids",
            "existing_field_boxes", "goal_grid", "spans_m")
    locked = template["inputs_sha256"]
    for path, sha in locked.items():
        assert cycle.file_sha(cycle.ROOT / path) == sha, path
    evidence = [original.RUN / f"{role}.stderr" for role in ("main", "audit")]
    evidence += [original.RUN / f"{role}_result.json" for role in ("main", "audit")]
    for path in evidence:
        if path.suffix == ".stderr":
            assert "File too large" in path.read_text()
        else:
            assert path.stat().st_size == template["max_file_bytes"]
    inputs = {original_auth, *evidence, *(cycle.ROOT / path for path in locked),
              *cycle.verified_index(original.DOC, evidence)}
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-offset-region-grid-recovery",
                   {key: template[key] for key in keys}, inputs)


def findings(result, status):
    if result is not None:
        for part in result["parts"]:
            main, audit = (RUN / role / part["name"] for role in ("main", "audit"))
            assert main.read_bytes() == audit.read_bytes() and cycle.file_sha(main) == part["sha256"]
    return original.findings(result, status)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)

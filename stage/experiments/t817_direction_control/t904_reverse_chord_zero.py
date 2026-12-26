"""Offline zero-step qualification for the T904 reverse-chord design.

This pass checks only the immutable task mapping and endpoint geometry. It does
not construct MuJoCo state and cannot certify body clearance or initial lidar.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261206/global_static_fixed_panel"
RUN = ROOT / "stage/runs/t817_direction_control/t904_reverse_chord_zero"
SOURCE = DOC / "T895_OPEN_SIDE_DESIGN.json"
DESIGN = DOC / "T904_REVERSE_CHORD_DESIGN.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    source = json.loads(SOURCE.read_text())
    long_cards = [
        (name, card)
        for name, card in source["cards"].items()
        if float(card["job"]["case"]["distance_m"]) > 12.0
    ]
    assert len(long_cards) == 8

    rows = []
    scene_hashes = set()
    distances = []
    for name, card in long_cards:
        job = card["job"]
        start = np.asarray(job["fullfield_start_pose"][:2], dtype=np.float64)
        goal = np.asarray(job["fullfield_goal_xy"], dtype=np.float64)
        distance = float(np.linalg.norm(start - goal))
        reverse_yaw = math.atan2(float(start[1] - goal[1]), float(start[0] - goal[0]))
        scene_hash = card["reset"]["scene_sha256"]
        scene_hashes.add(scene_hash)
        distances.append(distance)
        assert abs(distance - float(job["case"]["distance_m"])) <= 1e-12
        assert max(abs(float(v)) for v in start) < 7.5
        assert max(abs(float(v)) for v in goal) < 7.5
        assert abs(reverse_yaw - float(job["fullfield_start_pose"][2])) > 1e-6
        rows.append(
            {
                "source_task": name,
                "sector": int(job["start_sector"]),
                "scene_sha256": scene_hash,
                "source_start_xy": start.tolist(),
                "source_goal_xy": goal.tolist(),
                "reverse_start_xy": goal.tolist(),
                "reverse_goal_xy": start.tolist(),
                "reverse_yaw_rad": reverse_yaw,
                "distance_m": distance,
                "source_distance_m": float(job["case"]["distance_m"]),
                "endpoint_bound_pass": True,
            }
        )

    assert len(scene_hashes) == 1
    assert max(distances) - min(distances) < 1e-12
    result = {
        "state": "OFFLINE_ENDPOINT_GEOMETRY_PASS_NATIVE_CLEARANCE_PENDING",
        "source_design": str(SOURCE.relative_to(ROOT)),
        "source_design_sha256": sha256(SOURCE),
        "design_sha256": sha256(DESIGN),
        "task_count": len(rows),
        "scene_sha256": next(iter(scene_hashes)),
        "distance_range_m": [min(distances), max(distances)],
        "endpoint_bound_pass_count": len(rows),
        "native_steps": 0,
        "policy_or_optimizer_updates": 0,
        "native_clearance_and_lidar_checks": "pending",
        "rows": rows,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (RUN / "LOCAL_READBACK.json").write_text(
        json.dumps(
            {
                "state": "LOCAL_SHA256_READBACK_PASS",
                "members": [
                    {
                        "path": str(SOURCE.relative_to(ROOT)),
                        "sha256": sha256(SOURCE),
                        "bytes": SOURCE.stat().st_size,
                    },
                    {
                        "path": str(DESIGN.relative_to(ROOT)),
                        "sha256": sha256(DESIGN),
                        "bytes": DESIGN.stat().st_size,
                    },
                    {
                        "path": str(Path(__file__).relative_to(ROOT)),
                        "sha256": sha256(Path(__file__)),
                        "bytes": Path(__file__).stat().st_size,
                    },
                    {
                        "path": str((RUN / "RESULT.json").relative_to(ROOT)),
                        "sha256": sha256(RUN / "RESULT.json"),
                        "bytes": (RUN / "RESULT.json").stat().st_size,
                    },
                ],
                "native_steps": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(json.dumps({"state": result["state"], "tasks": len(rows), "distance_m": distances[0]}))


if __name__ == "__main__":
    main()

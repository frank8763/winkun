"""One registered static qualification of the locked shallow three-post root."""

import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_shallow_three_posts_static_draft as draft
from memory_weighted_north_suffix_ray_transition import ray_row


cycle, candidate, coverage = draft.cycle, draft.candidate, draft.coverage
DOC = cycle.DOC / "north_shallow_three_posts_static"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROOT_FILE = DOC / "ROOT.json"


def solve(auth, role, guard=None):
    import mujoco

    if guard is None:
        guard = cycle.worker_guard(RUN, auth, role)
    guard()
    root = cycle.read(ROOT_FILE)
    expected = cycle.read(draft.EVIDENCE)
    assert root == cycle.read(draft.LOCK) and cycle.file_sha(ROOT_FILE) == expected["draft_lock_sha256"]
    assert mujoco.__version__ == "3.9.0"
    measured = json.loads(json.dumps(candidate.summarize(role), allow_nan=False))
    assert measured["start"] == root["start"] and measured["goal"] == root["goal"]
    assert measured["yaw_deg"] == root["start_yaw_deg"]
    sweeps = draft.geometry_report(root, role)
    source, boxes = cycle.load_coverage(coverage.RUN, role, guard)
    guard()
    assert source["coverage"]["sha256"] == expected["source_index_sha256"]
    assert measured["route"] == expected["route"] and measured["early_late_lidar"] == expected["early_late_lidar"]
    assert len(boxes) == 20816 and source["source_routes"] == 94
    witnesses = {key: dict(measured["route"][key], limiting_box_m=boxes[measured["route"][key]["box_index"]].tolist())
                 for key in ("early", "late")}
    for section, row in sweeps.items():
        assert row["body_gap_m"] == expected["sweeps"][section]["body_gap_m"]
        assert row["field_m"] == expected["sweeps"][section]["field_m"]
    obstacles, _, _, _ = coverage.geometry_sources(role)
    for name, post in root["obstacles"].items():
        obstacles[name] = dict(obstacles[name], position=post["center_xyz_m"])
    distances = [*root["early_probes_m"], *root["late_probes_m"]]
    frames = dict(poses=np.column_stack((candidate.START + np.asarray(distances)[:, None] * candidate.FORWARD,
                                        np.full(len(distances), root["start_yaw_rad"]))),
                  states=np.zeros((len(distances), 120)), actions=np.zeros((len(distances), 2)))
    packets, matches = [], True
    for i, progress in enumerate(distances):
        guard()
        rays = [ray_row(frames, i, j, obstacles, role == "audit", mujoco) for j in range(48)]
        predictions = [dict(index=r["ray"], bearing_deg=r["relative_bearing_deg"],
                            first_surface=r["predicted_surface"], distance_m=r["predicted_m"]) for r in rays]
        matches &= predictions == expected["all_ray_predictions"][i]["first_returns"]
        packets.append(dict(progress_m=progress, origin_xyz_m=rays[0]["origin_m"], first_returns=predictions))
    gates = dict(route=min(x["margin_m"] for x in measured["route"].values()) >= .65,
                 identity=not measured["reverse_matches"] and not measured["evaluation"]["exact"]
                 and not measured["evaluation"]["joint_near"],
                 geometry=min(row["body_gap_m"] for row in sweeps.values()) > 0.,
                 field=min(row["field_m"] for row in sweeps.values()) >= .30,
                 surface_separation=min(min(x) for x in measured["move_geometry_gaps_m"].values()) > 0.,
                 reference=measured["reference_m"] >= .30, target=measured["target_m"] >= .50,
                 early_and_terminal_returns=matches)
    return dict(state="STAGE_NORTH_SHALLOW_THREE_POSTS_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()), obstacle_layout=obstacles,
                coverage_records=94, coverage_boxes=20816, route=measured["route"],
                witnesses=witnesses, sweeps=sweeps, packets=packets,
                visible_obstacles=measured["early_late_lidar"], native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0)


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    root, _, source_hashes = draft.verify_locked_inputs()
    check = cycle.read(draft.DOC / "STATIC_ENTRY_PREFLIGHT.json")
    for path, digest in check["draft_input_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / path) == digest
    if not ROOT_FILE.exists():
        shutil.copyfile(draft.LOCK, ROOT_FILE)
    assert ROOT_FILE.read_bytes() == draft.LOCK.read_bytes()
    more = [draft.LOCK, draft.EVIDENCE, draft.PROTOCOL, draft.DOC / "STATIC_ENTRY_PREFLIGHT.json", ROOT_FILE]
    config = {"root_file": str(ROOT_FILE.relative_to(cycle.ROOT)), "draft_root_id": root["id"]}
    cycle.register(DOC, RUN, ENTRY, "stage-north-shallow-three-posts-static", config,
                   {cycle.ROOT / q for q in source_hashes} | set(more))


def findings(result, status):
    if result is None:
        status["qualification_state"] = "STATIC_INCOMPLETE"
        return "# 三柱静态资格缺测\n\n保留执行记录及原始日志。 [执行](EXECUTION.json)\n"
    failed = [k for k, v in result["gates"].items() if not v]
    status["qualification_state"] = "CLOSED_STATIC_FAILURE" if failed else "STATIC_PASS_PENDING_ZERO_STEP"
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), failed_gates=failed))
    return ("# 北侧浅斜三柱静态资格\n\n"
            f"通过 {sum(result['gates'].values())}/{len(result['gates'])} 门。早晚段分离 "
            f"{result['route']['early']['margin_m']:.6f}／{result['route']['late']['margin_m']:.6f} 米，"
            f"末段全车净空 {result['sweeps']['terminal']['body_gap_m']:.6f} 米。"
            f"核 288 束首返回，失败门 {failed}。零原生和学习。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", coverage.qualification.pair.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)

"""Source and static verification for two exact, nonempty Stage fork prefixes."""

from pathlib import Path
import math
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as north
import memory_weighted_next_root_round as cycle
import memory_weighted_north_suffix_ray_transition as lidar
import memory_weighted_south_inner_terminal_wall_endpoints as south
import memory_weighted_volume_two_readback as volume

DOC = cycle.DOC / "north_south_same_prefix_qualification"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
NORTH_GEOMETRY = cycle.DOC / "north_wall_exit_geometry_contrast"
NORTH_GEOMETRY_RUN = cycle.RUN / NORTH_GEOMETRY.name
NORTH_ID = "train_endpoint_north_turn"
FORK = 8
KEYS = {"main": "north", "audit": "south"}
DONORS = {"north": 1, "south": 0}
POLICY_ORDER = ("T501", "T786")
core = north.prior


def relative(path):
    return str(path.relative_to(cycle.ROOT))


def load_npz(path):
    with np.load(path, allow_pickle=False) as stored:
        return dict(stored)


def pins():
    return dict(
        north=dict(root_file=relative(north.DOC / "ROOTS.json"),
                   reset_file=relative(north.RUN / "RESET_CHECKS.json"),
                   report_file=relative(north.RUN / "main_result.json"),
                   records=[relative(north.RUN / f"{NORTH_ID}_{w}.npz") for w in (0, 1)]),
        south=dict(root_file=relative(south.static.ROOT_FILE),
                   reset_file=relative(south.zero.RUN / "main_result.json"),
                   report_file=relative(south.RUN / "main_result.json"),
                   records=[relative(south.RUN / label / "complete_episode.npz") for label in ("main", "audit")]),
    )


def sources(auth, key, audit=False):
    pin = auth["sources"][key]
    root, reset, report = (cycle.read(cycle.ROOT / pin[name])
                           for name in ("root_file", "reset_file", "report_file"))
    records = [load_npz(cycle.ROOT / path) for path in pin["records"]]
    if key == "north":
        root, = (r for r in root["roots"] if r["id"] == NORTH_ID)
        reset, = (r for r in reset["resets"] if r["root"] == NORTH_ID)
        reset = {name: value for name, value in reset.items() if name != "root"}
        row, = (r for r in report["rows"] if r["root"] == NORTH_ID)
        assert row["qualifies_safe_vs_nonarrival"]
        endpoints = row["endpoints"]
        outcomes = ["arrival" if r["safe"] else "collision" if r["contact"] else "" for r in endpoints]
        hashes = [r["file_sha256"] for r in endpoints]
        assert all(not r["boundary"] for r in endpoints)
        root = dict(root, split="training_only", physics_step_s=.002, hold_physics_steps=100)
    else:
        assert root["split"] == "training_only" and reset["qualified"]
        reset = reset["reset"]
        assert report["qualifies_reverse"]
        endpoints = report["arms"]
        outcomes = [r["outcome"] for r in endpoints]
        hashes = [r["complete_sha256"] for r in endpoints]
    donor = DONORS[key]
    assert outcomes[donor] == "collision" and outcomes[1 - donor] == "arrival"
    assert reset["goal_xy"] == root["goal"] and reset["native_steps"] == 0
    assert root["cap"] == 34697 and root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100
    for weight, (record, outcome, digest, summary) in enumerate(zip(records, outcomes, hashes, endpoints, strict=True)):
        assert cycle.file_sha(cycle.ROOT / pin["records"][weight]) == digest
        assert record["scene"].item() == reset["scene_sha256"]
        assert core.sha(record["initial_native_integration"].tobytes()) == reset["integration_sha256"]
        assert core.same(record["initial_native_integration"], record["fork_integration"])
        assert core.sha(record["states"][0].tobytes()) == reset["initial120_sha256"]
        assert record["goal"].tolist() == root["goal"]
        assert record["states"].shape[1:] == (120,) and record["hold_hash"].shape == (len(record["states"]), 32)
        assert record["hold_hash"].dtype == np.uint8
        assert core.same(record["states"][1:, 117:119], record["actions"][:-1])
        assert len(record["actions"]) > FORK and np.all(record["weights"] == weight)
        assert core.same(record["actions"], record["blend"][:, weight])
        counts, flags = record["native_counts"], record["end_flags"]
        total = sum(map(int, counts)) if audit else int(counts.sum())
        assert np.all(counts[:-1] == 100) and total == summary["physics"] <= root["cap"]
        assert not flags[:-1].any() and flags[-1].tolist() == [int(outcome=="collision"), int(outcome=="arrival"), 0]
    return root, reset, records, outcomes, [r["physics"] for r in endpoints]


def query(record, audit):
    if audit:
        import struct
        payload = b"".join(struct.pack("<122f", *p, *a)
                           for p, a in zip(record["states"][:FORK], record["actions"][:FORK], strict=True))
        return payload + struct.pack("<120f", *record["states"][FORK])
    past = np.concatenate((record["states"][:FORK], record["actions"][:FORK]), axis=1)
    return past.astype("<f4", copy=False).tobytes() + record["states"][FORK].astype("<f4", copy=False).tobytes()


def static_solve(auth, role):
    import mujoco

    station = RUN / "static"
    guard = cycle.worker_guard(station, auth, role)
    audit = role == "audit"
    atlas = cycle.read(cycle.ROOT / auth["geometry"][role])
    north_check = cycle.read(NORTH_GEOMETRY_RUN / f"{role}_result.json")
    south_check = cycle.read(south.static.RUN / f"{role}_result.json")
    assert south_check["static_qualified"]
    result = []
    for key in ("north", "south"):
        root, identity, records, outcomes, steps = sources(auth, key, audit)
        geometries = dict(atlas["obstacles"])
        if key == "south":
            geometries = south.static.layout(root, {"obstacles": geometries})
        else:
            assert identity["scene_sha256"] == atlas["identity"]["scene_sha256"]
            assert north_check["native_physics_steps"] == 0
        assert len(geometries) == 21 and len(lidar.ANGLES) == 48
        record = records[DONORS[key]]
        field = root.get("field_xy_m", {"lower": [-7., -7.], "upper": [7., 7.]})
        lo, hi = np.asarray(field["lower"]), np.asarray(field["upper"])
        xy = record["poses"][:FORK + 1, :2]
        assert ((xy > lo) & (xy < hi)).all()
        assert np.all((np.asarray(root["goal"]) > lo) & (np.asarray(root["goal"]) < hi))
        assert core.same(record["poses"][0], np.asarray(identity["actual_execution_pose"]))
        for k in range(FORK + 1):
            guard()
            for beam in range(48):
                reading = lidar.ray_row(record, k, beam, geometries, audit, None if audit else mujoco)
                assert reading["verified_surface"] is not None, (key, k, beam, reading)
        payload = query(record, audit)
        assert len(payload) == 4384
        result.append(dict(family=key, root=root["id"], outcomes=outcomes, archived_steps=steps,
                           donor=POLICY_ORDER[DONORS[key]], field=field, scene=identity["scene_sha256"],
                           reset=identity, query_sha256=core.sha(payload),
                           last_prefix_hold_sha256=record["hold_hash"][FORK-1].tobytes().hex(),
                           beam_readbacks=9 * 48, source_checked=True,
                           obstacles_sha256=core.sha(repr(sorted(geometries.items())).encode())))
    assert len({r["scene"] for r in result}) == 2
    return dict(state="STATIC_SOURCE_PASS", families=result, locked_hold_count=FORK,
                native=0, native_physics_steps=0, native_initializations=0, model_calls=0, optimizer_steps=0)


def static_inputs():
    groups = {
        north.DOC: [north.DOC / "ROOTS.json", north.RUN / "RESET_CHECKS.json", north.RUN / "main_result.json",
                    *(north.RUN / f"{NORTH_ID}_{i}.npz" for i in (0,1))],
        south.DOC: [south.RUN / "main_result.json",
                    *(south.RUN / name / "complete_episode.npz" for name in ("main","audit"))],
        south.zero.DOC: [south.zero.RUN / "main_result.json"],
        south.static.DOC: [south.static.ROOT_FILE, *(south.static.RUN / f"{role}_result.json" for role in KEYS)],
        NORTH_GEOMETRY: [NORTH_GEOMETRY_RUN / f"{role}_result.json" for role in KEYS],
        cycle.DOC / "training_geometry_inventory": [cycle.RUN / "training_geometry_inventory" /
                                                    f"{role}_result.json" for role in KEYS],
    }
    paths = {ENTRY, DOC / "PROTOCOL.md", DOC / "LITERATURE.md"}
    for folder, originals in groups.items():
        assert cycle.read(folder / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
        paths.update(originals)
        paths.update(cycle.verified_index(folder, originals))
        for file in folder.glob("*LAUNCH.json"):
            launch = cycle.read(file)
            if "unit" not in launch:
                launch["unit"] = cycle.read(folder / "AUTHORIZATION.json")["unit"]
            cycle.exited(launch)
            paths.add(file)
    return paths


def static_register(entry):
    auth = cycle.read(south.static.DOC / "AUTHORIZATION.json")
    geometry = auth["geometry"]
    inputs = static_inputs()
    config = dict(sources=pins(), geometry=geometry, fork_decision=FORK)
    cycle.register(DOC / "static", RUN / "static", entry, "stage-memory-weighted-pair-prefix-static",
                   config, inputs)


def static_findings(result, status):
    if result is None:
        return "# 同前缀静态源复核缺测\n\n原清单与执行日志保留。\n"
    return ("# 同前缀静态源复核通过\n\n两家族各核 432 束回波和原两端点。锁定决策 8、"
            "4,384 字节局部历史查询、实际命令及最后一个共同持有摘要。两角色逐字节一致。"
            "零物理、模型前向和学习。\n")


def dispatch(phase, entry, mode):
    if phase == "static":
        register, solve, findings = static_register, static_solve, static_findings
        supervisor = cycle.runner.supervise
    else:
        import memory_weighted_north_south_prefix_native as native

        if phase == "zero_step":
            register, solve, findings = native.zero_register, native.zero_solve, native.zero_findings
            supervisor = cycle.runner.supervise
        else:
            register, solve, findings = native.endpoint_register, native.endpoint_solve, native.endpoint_findings
            supervisor = south.endpoints.pair.supervise
    doc, run = DOC / phase, RUN / phase
    with patch.object(cycle, "READBACK", volume.ENTRY):
        if mode == "register":
            register(entry)
        elif mode == "close":
            cycle.close(doc, run, entry, findings)
        elif mode == "recover_backup":
            cycle.archive(doc, run, entry, recovery=True)
        elif phase == "endpoints":
            with patch.multiple(south.endpoints.pair, DOC=doc, RUN=run):
                cycle.run_worker(doc, run, entry, mode, solve, supervise=supervisor)
        else:
            cycle.run_worker(doc, run, entry, mode, solve, supervise=supervisor)

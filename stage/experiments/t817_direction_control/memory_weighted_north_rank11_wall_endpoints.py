"""Run exactly two frozen endpoints from the archived rank 11 reset."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_north_rank11_wall_closure as qualification
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints


cycle = qualification.cycle
core = endpoints.core
zero = qualification.zero
DOC = qualification.ROOT_DOC / "endpoints"
RUN = cycle.RUN / "north_rank11_wall_endpoints"
ENTRY = Path(__file__).resolve()
UNIT = "stage-north-rank11-wall-endpoints"
ROLES = tuple(endpoints.ROLE_WEIGHT)
POLICIES = ("T501", "T786")


def register():
    cycle.quiet()
    assert not (DOC / "AUTHORIZATION.json").exists() and not RUN.exists()
    static_doc, static_run = qualification.files("static")
    zero_doc, zero_run = qualification.files("zero_step")
    static_results = [static_run / f"{role}_result.json" for role in ROLES]
    zero_results = [zero_run / f"{role}_result.json" for role in ROLES]
    packets = [zero_run / f"{role}_factory" / "ZERO_STEP.json" for role in ROLES]
    inputs = {qualification.ROOT_FILE}
    for doc, paths, gate in ((static_doc, static_results, "static_qualified"),
                             (zero_doc, zero_results, "qualified")):
        inputs |= qualification.archive_input(doc, [*paths, doc / "ROOT.json", doc / "AUTHORIZATION.json"])
        execution = cycle.read(doc / "EXECUTION.json")
        assert execution["state"] == "INDEPENDENT_AUDIT_PASS"
        assert paths[0].read_bytes() == paths[1].read_bytes() and cycle.read(paths[0])[gate]
        assert (doc / "ROOT.json").read_bytes() == qualification.ROOT_FILE.read_bytes()
    inputs |= set(cycle.verified_index(zero_doc, packets)) | set(packets)
    assert packets[0].read_bytes() == packets[1].read_bytes()

    zero_auth = cycle.read(zero_doc / "AUTHORIZATION.json")
    frozen = qualification.SOUTH / "AUTHORIZATION.json"
    model_auth = cycle.read(frozen)
    keys = ("geometry", "topology", "envelope", "height_domain", "policies", "root_file")
    config = {key: zero_auth[key] for key in keys}
    assert config["policies"] == model_auth["policies"]
    for key in keys[:4]:
        for path in config[key].values():
            local = cycle.ROOT / path
            assert cycle.file_sha(local) == zero_auth["inputs_sha256"][path]
            inputs.add(local)
    anchor = cycle.ROOT / "stage/runs/t501_joint_command_repair/joint/proposal.pt.gz"
    assert anchor.is_file()
    for path in (anchor, core.ADAPTED):
        assert cycle.file_sha(path) == model_auth["inputs_sha256"][str(path.relative_to(cycle.ROOT))]
    inputs |= {frozen, anchor, core.ADAPTED}
    for key, paths in (("zero_step", zero_results), ("zero_packets", packets)):
        config[key] = {role: str(path.relative_to(cycle.ROOT))
                       for role, path in zip(ROLES, paths, strict=True)}
    cycle.register(DOC, RUN, ENTRY, UNIT, config, inputs, endpoints=True)


def open_qualified_session(expected, snapshot, session_type, worker, job, root, guard, charge, audit):
    session, before, old, moved, bvh = zero.open_training_session(
        session_type, worker, job, root, guard, charge, audit)
    try:
        assert before == expected["before"] and moved == expected["moved_obstacle_xyz"] and bvh == expected["bvh"]
        assert core.inspect_reset(session) == expected["reset"] == snapshot["reset"]
        assert core.same(session.initial, np.asarray(snapshot["integral"], dtype=np.float64))
        assert core.same(session.packet(), np.asarray(snapshot["observation"], dtype=np.float32))
        assert core.same(session.env.data.qpos, np.asarray(snapshot["qpos"], dtype=np.float64))
        history = [np.asarray(value).tolist() for value in session.w.get(session.env)]
        assert history == [expected["sensor_history"][key] for key in ("poses", "goals", "clocks")]
        assert not session.env._collision() and session.steps == session.env.data.time == 0
        return session, before, old, moved, bvh
    except BaseException:
        session.close()
        raise


def read_wall_and_target(auth, role, telemetry, arm):
    root = cycle.read(qualification.ROOT_FILE)
    height, body, topology, atlas = (cycle.read(cycle.ROOT / auth[key][role])
                                    for key in ("height_domain", "envelope", "topology", "geometry"))
    assert height["identity"] == body["identity"] == topology["identity"] == atlas["identity"]
    shapes = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    rows = body["rows"]
    pads = np.array([qualification.reference.tilt_pad(shapes[row["id"]], joints, height["domain"]["tilt_deg_max"],
                                                    role == "audit") for row in rows])
    lower = np.array([row["lower_m"] for row in rows]) - pads[:, None]
    upper = np.array([row["upper_m"] for row in rows]) + pads[:, None]
    # Keep invalid final posture out of the conditional wall diagnostic.
    valid = telemetry[:-1] if endpoints.inadmissible(arm["last_step"]) else telemetry
    goal_delta = np.asarray(root["goal"]) - telemetry[:, 2:4]
    distances = np.hypot(*goal_delta.T)
    closest = int(np.argmin(distances))
    result = dict(closest_m=round(float(distances[closest]), 9), closest_step=int(telemetry[closest, 0]),
                  wall_axis_step=None, complete_wall_pass_step=None, observed_wall_band_steps=0,
                  minimum_north_tip_gap_m=None)
    if not len(valid):
        return result
    wall = atlas["obstacles"][root["obstacle"]]
    center_x, center_y = root["obstacle_xy"]
    half_x, half_y = wall["size"][:2]
    west, east, north = center_x - half_x, center_x + half_x, center_y + half_y
    w, x, y, z = valid[:, 5:9].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    cosine, sine = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x_lo = (valid[:, 2:3] + np.minimum(cosine * lower[:, 0], cosine * upper[:, 0])
            + np.minimum(-sine * lower[:, 1], -sine * upper[:, 1]))
    x_hi = (valid[:, 2:3] + np.maximum(cosine * lower[:, 0], cosine * upper[:, 0])
            + np.maximum(-sine * lower[:, 1], -sine * upper[:, 1]))
    y_lo = (valid[:, 3:4] + np.minimum(sine * lower[:, 0], sine * upper[:, 0])
            + np.minimum(cosine * lower[:, 1], cosine * upper[:, 1]))
    overlap = (x_lo <= east) & (x_hi >= west)
    axis = np.flatnonzero(valid[:, 2] >= center_x)
    complete = np.flatnonzero((x_lo > east).all(axis=1))
    result.update(wall_axis_step=int(valid[axis[0], 0]) if len(axis) else None,
                  complete_wall_pass_step=int(valid[complete[0], 0]) if len(complete) else None,
                  observed_wall_band_steps=int(overlap.any(axis=1).sum()),
                  minimum_north_tip_gap_m=round(float(y_lo[overlap].min() - north - 1e-6), 7)
                  if overlap.any() else None)
    return result


def solve(auth, role):
    expected = cycle.read(cycle.ROOT / auth["zero_step"][role])
    snapshot = cycle.read(cycle.ROOT / auth["zero_packets"][role])
    adapter = SimpleNamespace(open_training_session=partial(open_qualified_session, expected, snapshot))
    with patch.multiple(endpoints, DOC=DOC, RUN=RUN, zero=adapter):
        result = endpoints.solve(auth, role)
    for worker, arm in zip(ROLES, result["arms"], strict=True):
        path = RUN / worker / "physics.f64"
        assert cycle.file_sha(path) == arm["telemetry_sha256"]
        telemetry = np.fromfile(path, dtype="<f8").reshape(-1, endpoints.ROW_SIZE)
        arm["wall_and_target"] = read_wall_and_target(auth, role, telemetry, arm)
    result["state"] = "STAGE_NORTH_RANK11_WALL_ENDPOINTS_AUDITED"
    return result


def findings(result, status):
    title = "# 北侧第 11 格固定双端点\n\n"
    if result is None:
        accounts = {}
        for role in ROLES:
            path = RUN / role / "ACCOUNT.json"
            if path.exists():
                accounts[role] = cycle.read(path)
        status.update(qualification_state="ENDPOINTS_INCOMPLETE", available_accounts=accounts)
        return title + "端点独审未完成。已执行步数与原始日志保留，缺测单列。 [执行](EXECUTION.json)\n"

    arms = result["arms"]
    assert result["native_attempts"] == len(arms) == 2
    total = sum(arm["physics"] for arm in arms)
    assert total == result["native_physics_steps"] <= 69394
    outcomes = [arm["outcome"] for arm in arms]
    different = result["qualifies_safe_vs_nonarrival"]
    direction = "T786" if result["qualifies_reverse"] else "T501" if different else None
    status.update(native_attempts=2, native_initializations=2, native=result["native"],
                  qualification_state="ENDPOINT_CONTRAST_PASS" if different else "ENDPOINT_GATE_NOT_MET",
                  arrival_branch=direction, eight_hold_pairs_added=0)
    cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(qualification.ROOT_FILE), outcomes=outcomes,
                qualifies_safe_vs_nonarrival=different, reverse_qualified=result["qualifies_reverse"],
                arrival_branch=direction, eight_hold_pairs_added=0))
    tracks = []
    for role, arm in zip(ROLES, arms, strict=True):
        path = RUN / role / "physics.f64"
        assert path.stat().st_size == arm["physics"] * endpoints.ROW_SIZE * 8
        tracks.append(dict(path=str(path.relative_to(cycle.ROOT)), sha256=arm["telemetry_sha256"],
                           outcome=arm["outcome"], historical_physics_steps=arm["physics"],
                           coverage_boxes=(arm["physics"] + 99) // 100,
                           exclusion_only=arm["complete_sha256"] is None,
                           root_file=str(qualification.ROOT_FILE.relative_to(cycle.ROOT))))
    cycle.write(DOC / "COVERAGE_ADDITION.json", dict(state="PENDING_CONTINUOUS_COVERAGE_UPDATE",
                added_routes=tracks, generated_coverage_boxes=0,
                closed_root_file=str((DOC / "CLOSED_ROOT.json").relative_to(cycle.ROOT))))
    labels = dict(arrival="安全到达", collision="碰撞", timeout="超时", boundary="场界截停",
                  posture_domain_exit="姿态超域截停", missing="缺测")
    lines = ["| 分支 | 终局 | 物理步 | 最近目标距 m | 参考点过轴步 | 全车包络离墙步 | 北端净空下界 m |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, arm in zip(POLICIES, arms, strict=True):
        row = arm["wall_and_target"]
        axis, past = row["wall_axis_step"], row["complete_wall_pass_step"]
        gap = row["minimum_north_tip_gap_m"]
        lines.append(f"| {name} | {labels[arm['outcome']]} | {arm['physics']:,} | {row['closest_m']:.9f} | "
                     f"{axis if axis is not None else '—'} | {past if past is not None else '—'} | "
                     f"{format(gap, '.6f') if gap is not None else '—'} |")
    detail = f"整回合对照通过，安全到达臂为 {direction}。" if different else "整回合对照门未通过。"
    lines.extend(["", f"{detail} 共 {total:,} 物理步，零学习。两角色分别核对两臂命令和终局。"
                  "同墙剖面读数为姿态域内逐步诊断。八持有资格新增 0。 [执行](EXECUTION.json)"])
    return title + "\n".join(lines) + "\n"


if __name__ == "__main__":
    role, = sys.argv[1:]
    with patch.object(cycle, "READBACK", qualification.pair.volume.ENTRY):
        if role == "register":
            register()
        elif role == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif role == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            with patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
                cycle.run_worker(DOC, RUN, ENTRY, role, solve, supervise=endpoints.pair.supervise)

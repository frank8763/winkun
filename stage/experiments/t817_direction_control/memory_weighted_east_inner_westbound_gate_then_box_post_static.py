"""One registered static-only Stage source; no native reset or policy calls."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_central_left_north_cluster_static as previous
import memory_weighted_post_gate_paired_source_screen as screen
import memory_weighted_southwest_apron_driver as driver
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_south_interior_right_arc import tilt_pad
from memory_weighted_north_suffix_ray_transition import ray_row

runner, core, prior = previous.runner, previous.core, previous.prior
ROOT = core.ROOT
KEY = "east_inner_westbound_gate_then_box_post_static"
DOC = previous.DOC.with_name(KEY)
RUN = previous.RUN.with_name(KEY)
ENTRY = Path(__file__).resolve()
SOURCE = RUN.with_name("post_gate_paired_source_screen")


def packets(root, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["late_probes_m"]
    start = np.asarray(root["start"])
    xy = start + np.asarray(probes)[:, None] * [-1., 0.]
    frames = dict(poses=np.column_stack((xy, np.full(len(probes), math.pi))),
                  states=np.zeros((len(probes), 120)), actions=np.zeros((len(probes), 2)))
    result = []
    for i, progress in enumerate(probes):
        guard()
        beams = [ray_row(frames, i, beam, obstacles, audit, engine) for beam in range(48)]
        first = {name: min(((r["predicted_m"], r["ray"]) for r in beams
                           if r["predicted_surface"] == name and r["predicted_m"] <= 2.20
                           and 15. <= spec["side"] * r["relative_bearing_deg"] <= 80.), default=None)
                 for name, spec in root["obstacles"].items() if spec.get("side") in (-1, 1)}
        result.append(dict(progress_m=progress, origin_m=beams[0]["origin_m"], first=first,
                           beams=[[r["ray"], r["relative_bearing_deg"], r["predicted_surface"],
                                   r["predicted_m"]] for r in beams]))
    return result


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    audit = role == "audit"
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    assert start.tolist() == [3.9, -1.5] and goal.tolist() == [1., -1.5]
    index = core.read(SOURCE / f"{role}_result.json")
    chunks = []
    for part in index["coverage"]["chunks"]:
        guard()
        path = SOURCE / role / part["file"]
        assert driver.file_sha(path) == part["sha256"]
        chunks.append(np.fromfile(path, dtype="<f8").reshape(-1, 2, 2))
    boxes = np.concatenate(chunks)
    assert len(boxes) == 17274 and index["source_routes"] == 78
    assert core.sha(boxes.astype("<f8").tobytes()) == index["coverage"]["sha256"]
    candidate, = [r for r in index["admitted"] if r["start_center"] == root["start"]
                  and r["goal_center"] == root["goal"]]
    atlas, topology, envelope, height = (core.read(ROOT / auth[k][role])
        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    ids = [r["id"] for r in envelope["rows"]]
    assert len(ids) == len(geoms) == 26 and height["observed_domain_complete"]
    pads = np.array([tilt_pad(geoms[g], joints, height["domain"]["tilt_deg_max"], audit)
                     for g in ids])[:, None]
    local_lo = np.array([r["lower_m"] for r in envelope["rows"]])
    local_hi = np.array([r["upper_m"] for r in envelope["rows"]])
    # Exact cardinal rotation avoids an unreported floating yaw approximation.
    body_lo, body_hi = -local_hi - pads, -local_lo + pads
    obstacles = {k: dict(v) for k, v in atlas["obstacles"].items()}
    for name, spec in root["obstacles"].items():
        old = obstacles[name]
        assert old["kind"] == spec["kind"] and old["quaternion"] == [1., 0., 0., 0.]
        obstacles[name] = dict(old, position=[*spec["xy"], old["position"][2]])
    assert len(obstacles) == 21
    terminal = goal + [root["terminal_approach_m"], 0.]
    beyond = goal - [root["beyond_goal_m"], 0.]
    lateral = np.array([0., root["terminal_lateral_halfwidth_m"]])
    sweeps = dict(nominal=(body_lo + np.minimum(start, goal), body_hi + np.maximum(start, goal)),
                  terminal=(body_lo + np.minimum(terminal, beyond) - lateral,
                            body_hi + np.maximum(terminal, beyond) + lateral))
    gaps = {name: prior.vehicle.geometry_gaps(*sweep, obstacles, ids, guard, audit)
            for name, sweep in sweeps.items()}
    minima = {name: min((value, obstacle, geom) for obstacle, row in values.items()
                       for geom, value in row.items()) for name, values in gaps.items()}
    witnesses = {}
    for key, a, b in (("early", start - [.15, 0.], terminal),
                      ("late", terminal, goal + [.65, 0.]), ("full", start, goal)):
        w = screen.canonical_distance(np.minimum(a, b), np.maximum(a, b), boxes, audit)
        route = int(np.searchsorted(index["coverage"]["group_offsets"], w["box_index"], side="right")) - 1
        witnesses[key] = dict(w, source=index["route_index"][route], coverage=boxes[w["box_index"]].tolist())
    closed = core.read(DOC / "CLOSED_ROOTS.json")["roots"]
    starts, goals = (list(index[k]) for k in ("start_identity_boxes", "goal_identity_boxes"))
    for r in closed:
        starts.append([r["start"], r["start"]]); goals.append([r["goal"], r["goal"]])
    rect = prior.space.screen.attribution.reuse.space.prior.rect_gap
    gap = prior.vehicle.straight.gap
    low, high = (np.asarray(root["field_xy_m"][k]) for k in ("lower", "upper"))
    margins = dict(start=prior.lower(rect(start, start, np.asarray(starts), audit)),
                   goal=prior.lower(rect(goal, goal, np.asarray(goals), audit)),
                   field=prior.lower(min(min((a-low).min(), (high-b).min()) for a, b in sweeps.values())),
                   reference=gap(start[None], beyond[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    separation = {}
    for name in root["obstacles"]:
        shape = obstacles[name]
        center = np.asarray(shape["position"][:2])
        extent = np.asarray(shape["size"][:2] if shape["kind"] == "box" else [shape["size"][0]] * 2)
        separation[name] = dict(field_m=prior.lower(min((center-extent-low).min(), (high-center-extent).min())),
            other_m=prior.lower(min(prior.cluster.solid_gap(shape, other, audit)
                                   for key, other in obstacles.items() if key != name)))
    jobs = core.read(ROOT / auth["evaluation_ids"])["jobs"]
    match = prior.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    duplicate = [r["id"] for r in closed if any(r.get(k) == root[k]
                 for k in ("id", "family", "parent_reset", "goal_lineage", "seed"))
                 or max(math.dist(start, r["start"]), math.dist(goal, r["goal"])) <= .65]
    observations = packets(root, obstacles, guard, audit)
    echoes = [p["first"] for p in observations]
    gates = dict(route=min(witnesses[k]["margin_m"] for k in ("early", "late")) >= .65,
        endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
        training_identity=not duplicate, evaluation_identity=not match["exact"] and not match["joint_near"],
        field=margins["field"] >= .30, body=min(v[0] for v in minima.values()) > 0.,
        reference=margins["reference"] >= .30, target=margins["target"] >= .50,
        obstacle_separation=all(min(v.values()) > 0. for v in separation.values()),
        early_opposed_wall_tips=all(echoes[0][k] is not None and sum(e[k] is not None for e in echoes[:4]) >= 3
                                  for k in root["early_gate_surfaces"]),
        early_downstream_post=echoes[0]["real_circle_obs_10"] is not None
                              and sum(e["real_circle_obs_10"] is not None for e in echoes[:4]) >= 3,
        later_opposed_box=echoes[0]["real_rect_obs_9"] is None
                           and all(e["real_rect_obs_9"] is not None for e in echoes[4:]))
    guard()
    return dict(state="STAGE_EAST_INNER_WESTBOUND_GATE_THEN_BOX_POST_STATIC_AUDITED",
        root=root["id"], static_qualified=all(gates.values()), gates=gates, margins_m=margins,
        minimum_body_m=minima, per_geometry_m=gaps, obstacle_separation=separation,
        route_witnesses=witnesses, packets=observations, route_count=78, coverage_boxes=len(boxes),
        out_of_bounds_exclusions=9, selected_region=candidate, closed_root_count=len(closed),
        closed_matches=duplicate, evaluation_match=match, native_initializations=0, native=0,
        native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


def register():
    assert os.sched_getaffinity(0) == {14}
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    base = core.read(previous.DOC / "AUTHORIZATION.json")
    auth = {k: base[k] for k in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")}
    paths = {ENTRY, DOC / "ROOT.json", DOC / "PROTOCOL.md", DOC / "CLOSED_ROOTS.json",
             DOC / "PREFLIGHT.json", DOC / "LITERATURE.md", Path(driver.__file__).resolve(),
             ENTRY.with_name("memory_weighted_block_readback.py")}
    # Freeze the actual imported repository sources, not unrelated historical runs.
    for module in tuple(sys.modules.values()):
        value = getattr(module, "__file__", None)
        if value and str(value).endswith(".py"):
            p = Path(value).resolve()
            if p.is_relative_to(ROOT): paths.add(p)
    for k in ("geometry", "topology", "envelope", "height_domain"):
        paths.update(ROOT / p for p in auth[k].values())
    paths.add(ROOT / auth["evaluation_ids"])
    for role in ("main", "audit"):
        result = SOURCE / f"{role}_result.json"; paths.add(result)
        for item in core.read(result)["coverage"]["chunks"]:
            paths.add(SOURCE / role / item["file"])
    for source_doc in (previous.DOC, DOC.with_name("post_gate_paired_source_screen")):
        for name in ("BACKUP_READBACK_RECEIPT.json", "RESTORE_INDEX.json", "EXECUTION.json"):
            paths.add(source_doc / name)
        assert core.read(source_doc / "BACKUP_READBACK_RECEIPT.json")["state"] == driver.VERIFIED
    assert not any(term in str(p) for p in paths for term in ("dev_task6_00", "dev_task6_23", "dev_task6_21"))
    now = time.time()
    auth.update(state="REGISTERED_STAGE_" + KEY.upper(), unit="stage-memory-weighted-east-inner-west-gate-static.service",
        root_file=str((DOC / "ROOT.json").relative_to(ROOT)), region_run=str(SOURCE.relative_to(ROOT)),
        role_cpus={"main": 14, "audit": 15}, role_limit_s=85, start_epoch=now, stop_epoch=now+240,
        scout_wait_stop_epoch=now+120, run_bytes_max=2**21, max_file_bytes=192*1024,
        transport_admission_limit_s=40, transport_limit_s=150, max_initializations_per_role=0,
        max_native=0, max_physics=0, max_model_calls=0, max_optimizer_steps=0,
        max_sampling_calls=0, max_acceptance=0,
        inputs_sha256={str(p.relative_to(ROOT)): driver.file_sha(p) for p in sorted(paths)})
    core.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(auth["unit"].removesuffix(".service"), "14-15", 245,
                  (ENTRY, "supervise"), DOC / "LAUNCH.json")


def close():
    auth, launch = (core.read(DOC / p) for p in ("AUTHORIZATION.json", "LAUNCH.json"))
    final = driver.properties(auth["unit"], ("MainPID", "Result", "ActiveState"))
    assert final["MainPID"] == "0" and final["ActiveState"] in ("inactive", "failed")
    status = core.read(RUN / "PROGRESS.json")
    assert (launch["pid"], launch["startticks"]) == (status["supervisor_pid"], status["supervisor_startticks"])
    identities = [(launch["pid"], launch["startticks"])] + [(v["pid"], v["startticks"]) for v in status["roles"].values()]
    assert all(driver.startticks(pid) != tick for pid, tick in identities)
    status.update(systemd_final=final, identities_exited_verified=True, native_initializations=0,
                  native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                  sampling_calls=0, acceptance=0, zero_step_started=False, endpoint_started=False)
    if status["state"] == "INDEPENDENT_AUDIT_PASS":
        assert (RUN / "main_result.json").read_bytes() == (RUN / "audit_result.json").read_bytes()
        result = core.read(RUN / "main_result.json")
        passed = result["static_qualified"]
        status.update(result_sha256=driver.file_sha(RUN / "main_result.json"), main_and_cold_byte_identical=True,
                      qualification_state="STATIC_PASS_PENDING_ZERO_STEP" if passed else "CLOSED_STATIC_FAILURE")
        summary = "\n".join(["| 静态门 | 结论 |", "| --- | --- |",
                    *[f"| {k} | {'通过' if v else '失败'} |" for k, v in result["gates"].items()]])
        detail = f"\n\n场界 {result['margins_m']['field']:.9f} 米；参考弧 {result['margins_m']['reference']:.9f} 米；目标 {result['margins_m']['target']:.9f} 米。全车名义／末段下界 {result['minimum_body_m']['nominal'][0]:.9f}／{result['minimum_body_m']['terminal'][0]:.9f} 米。"
        next_text = ("静态全过；下一独立有界块才核同一锁定根的原生零步，零步和读回通过后才登记 T501、T786 各一次。"
                     if passed else "本固定根以静态失败关闭，保留全原件和失败门用于排重。不调整几何、探针、目标、种子或门槛，不启动本根零步及端点。")
        if not passed:
            core.write(DOC / "CLOSED_ROOT.json", dict(state="CLOSED_STATIC_FAILURE",
                       root=core.read(DOC / "ROOT.json"), failed_gates=[k for k, v in result["gates"].items() if not v]))
    else:
        summary, detail = f"工程块未完成：{status['state']}。保留缺测与原件。", ""
        next_text = "先核工程失败和已耗预算；无静态资格，不执行原生零步或端点。"
    core.write(DOC / "EXECUTION.json", status)
    (DOC / "FINDINGS.md").write_text("# 东部内带西向墙门后箱柱静态结果\n\n" + summary + detail +
        "\n\n78 条路线／17,274 个覆盖盒；9 条越界只排除。主冷各 CPU14／15、单线程、含 SMT 连续隔离30秒。新增初始化、原生、物理、模型前向和学习均零。异终局 1/2、同前缀0，心跳停止。 [协议](PROTOCOL.md) · [执行](EXECUTION.json)\n")
    (DOC / "NEXT.md").write_text("# 接续条件\n\n" + next_text + "异终局 1/2、同前缀0。心跳保持停止。\n")
    driver.launch(auth["unit"].removesuffix(".service") + "-backup", "14", 195,
        (ENTRY.with_name("memory_weighted_block_readback.py"), DOC, RUN, ENTRY, "supervise"), DOC / "TRANSPORT_LAUNCH.json")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "register": register()
    elif mode == "close": close()
    else:
        auth = core.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
            if mode == "supervise":
                with pause_on_overlap(runner, RUN): runner.supervise(auth)
            else:
                assert mode in auth["role_cpus"]
                core.write(RUN / f"{mode}_result.json", solve(auth, mode))

"""Bounded static and zero-step qualification for the fixed north rank 11 corridor."""

from pathlib import Path
import math
import shutil
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_south_prefix as pair
import memory_weighted_south_inner_terminal_wall_static as reference
import memory_weighted_northwest_corner_box_departure_zero_step as zero
from memory_weighted_arm_drive_height_domain import conditional_height

cycle, screen = reference.cycle, reference.screen
ROOT_DOC = cycle.DOC / "north_rank11_wall"
ROOT_FILE = ROOT_DOC / "ROOT.json"
ENTRY = Path(__file__).resolve()
SOUTH = cycle.DOC / "south_inner_terminal_wall_endpoints"
BASE = cycle.DOC / "south_inner_terminal_wall_static"
SOURCES = (
    (SOUTH, cycle.RUN / SOUTH.name, ((-0.85, -3.25),) * 2, ((1, 0, 0), (0, 1, 0))),
    (pair.DOC / "endpoints", cycle.RUN / (pair.DOC.name + "_endpoints"),
     ((4.42, 5.76), (-0.85, -3.25)), ((1, 0, 0),) * 2),
    (cycle.DOC / "north_south_early_handoff_020", cycle.RUN / "north_south_early_handoff_020",
     ((4.42, 5.76), (-0.85, -3.25)), ((1, 0, 0),) * 2),
)
CLOSED_SOUTH = SOUTH / "CLOSED_ROOT.json"


def files(block):
    name = "static_output_recovery" if block == "static" else block
    return ROOT_DOC / name, cycle.RUN / (ROOT_DOC.name + "_" + name)


def archive_input(doc, paths):
    cycle.verified_close(doc)
    resume = doc / "TRANSPORT_RESUME_LAUNCH.json"
    extra = {resume} if resume.exists() else set()
    if extra:
        assert cycle.exited(cycle.read(resume))["Result"] == "success"
    return set(paths) | extra | set(cycle.verified_index(doc, [*paths, *extra]))


def register(block):
    doc, run = files(block)
    base = cycle.read(BASE / "AUTHORIZATION.json")
    config = {key: base[key] for key in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")}
    config.update(root_file=str(ROOT_FILE.relative_to(cycle.ROOT)),
                  policies=cycle.read(SOUTH / "AUTHORIZATION.json")["policies"],
                  known_scenes=[], known_integrals=[])
    inputs = {ROOT_FILE, ROOT_DOC / "LITERATURE.md", cycle.DOC / "NORTH_RANK11_WALL_STATIC_ZERO_STEP_DRAFT.md"}
    if block == "static":
        prior_doc = ROOT_DOC / "static_recovery"
        prior_run = cycle.RUN / (ROOT_DOC.name + "_static_recovery")
        failed = [prior_doc / "EXECUTION.json", *(prior_run / f"{role}{ext}" for role in ("main", "audit")
                  for ext in ("_result.json", ".stderr"))]
        inputs |= archive_input(prior_doc, failed)
        for source in failed:
            shutil.copy2(source, doc / ("prior_" + source.name))
        inputs.update(doc.glob("prior_*"))
    primary = {cycle.ROOT / path for key in ("geometry", "topology", "envelope", "height_domain")
               for path in config[key].values()} | {cycle.ROOT / config["evaluation_ids"]}
    for path in primary:
        assert cycle.file_sha(path) == base["inputs_sha256"][str(path.relative_to(cycle.ROOT))]
    inputs |= primary
    if block == "static":
        cycle.verified_close(screen.DOC)
        inputs |= cycle.coverage_inputs(screen.DOC, screen.RUN)
        inputs |= archive_input(SOUTH, [CLOSED_SOUTH])
        for old_doc, old_run, _, _ in SOURCES:
            inputs |= archive_input(old_doc, [old_run / r / "physics.f64" for r in ("main", "audit")])
        screen_auth = cycle.read(screen.DOC / "AUTHORIZATION.json")
        for path, digest in screen_auth["inputs_sha256"].items():
            if path.endswith(("/ROOT.json", "/CLOSED_ROOT.json", "/CLOSED_ROOTS.json")):
                local = cycle.ROOT / path
                assert cycle.file_sha(local) == digest
                inputs.add(local)
    else:
        parent_doc, parent_run = files("static")
        results = {role: parent_run / f"{role}_result.json" for role in ("main", "audit")}
        assert cycle.read(results["main"])["static_qualified"]
        assert (parent_doc / "ROOT.json").read_bytes() == ROOT_FILE.read_bytes()
        inputs |= archive_input(parent_doc, [parent_doc / "ROOT.json", *results.values()])
        config["static"] = {role: str(path.relative_to(cycle.ROOT)) for role, path in results.items()}
        origin = cycle.DOC / "south_inner_terminal_wall_zero_step"
        source = cycle.read(origin / "AUTHORIZATION.json")
        for key in ("known_scenes", "known_integrals"):
            config[key] = source[key]
        inputs.add(origin / "AUTHORIZATION.json")
    for source in (ROOT_FILE, ROOT_DOC / "LITERATURE.md", Path(__file__).resolve()):
        target = doc / source.name
        if not target.exists():
            shutil.copy2(source, target)
        assert source.read_bytes() == target.read_bytes()
        inputs.add(target)
    unit = "stage-north-rank11-wall-static-output-recovery" if block == "static" else "stage-north-rank11-wall-zero-step"
    cycle.register(doc, run, ENTRY, unit,
                   config, inputs, zero=block == "zero_step")


def extra_boxes(guard, audit):
    groups, sources = [], []
    for _, run, resets, flags in SOURCES:
        for role, initial, expected in zip(("main", "audit"), resets, flags, strict=True):
            guard()
            path = run / role / "physics.f64"
            rows = np.fromfile(path, dtype="<f8").reshape(-1, 20)
            assert np.isfinite(rows).all() and not rows[:-1, 16:].any()
            assert rows[-1, 16:19].tolist() == list(expected) and rows[-1, 19] == expected[0]
            np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
            np.testing.assert_allclose(rows[:, 1], rows[:, 0] * .002, atol=1e-8, rtol=0.)
            points = np.vstack((initial, rows[:, 2:4]))
            boxes = []
            for begin in range(0, len(rows), 100):
                chunk = points[begin:begin + 101]
                if audit:
                    boxes.append(([min(chunk[:, 0]), min(chunk[:, 1])], [max(chunk[:, 0]), max(chunk[:, 1])]))
                else:
                    boxes.append((chunk.min(axis=0), chunk.max(axis=0)))
            groups.append(np.asarray(boxes))
            sources.append(dict(path=str(path.relative_to(cycle.ROOT)), boxes=len(boxes), physics=len(rows)))
    return groups, sources


def static_solve(auth, role):
    _, run = files("static")
    guard = cycle.worker_guard(run, auth, role)
    audit = role == "audit"
    root = cycle.read(ROOT_FILE)
    index, old_boxes = cycle.load_coverage(screen.RUN, role, guard)
    cell = index["admitted"][root["region_rank"] - 1]
    assert [cell["start_center"], cell["goal_center"]] == [root["start"], root["goal"]]
    assert cell["direction"] == root["direction"] == 0 and not cell["reversed_closed_matches"]
    additions, sources = extra_boxes(guard, audit)
    boxes = np.concatenate([old_boxes, *additions])
    assert len(old_boxes) == 19077 and index["source_routes"] == 86 and len(boxes) == 20122
    start, goal = map(np.array, (root["start"], root["goal"]))
    south = cycle.read(CLOSED_SOUTH)["root"]
    terminal, beyond = goal - [1.30, 0.], goal + [1.50, 0.]
    canonical = reference.grid.canonical_distance
    ranges = dict(early=(start + [.15, 0.], terminal, boxes), late=(terminal, goal - [.65, 0.], boxes))
    for k, coords in (("start", start), ("goal", goal)):
        ranges[k] = (coords, coords, np.array(index[k + "_identity_boxes"] + [[south[k], south[k]]]))
    witnesses = {}
    for key, (lo, hi, covered) in ranges.items():
        row = canonical(lo - .125, hi + .125, covered, audit)
        row["box"] = covered[row["box_index"]].tolist()
        if covered is boxes:
            end_indices = [*index["coverage"]["group_offsets"][1:],
                           *(len(old_boxes) + np.cumsum([len(group) for group in additions])).tolist()]
            group = int(np.searchsorted(end_indices, row["box_index"], side="right"))
            row["source"] = ([r["path"] for r in index["route_index"]] + [r["path"] for r in sources])[group]
        witnesses[key] = row
    jobs = cycle.read(cycle.ROOT / auth["evaluation_ids"])["jobs"]
    match = reference.geometry.cluster.roles.match_role(root, {"integration_sha256": "pending"}, jobs, .65, audit)
    ids = ("id", "family", "parent_reset", "goal_lineage", "seed")
    prior = [*screen.closed_roots(), south]
    conflicts = [other["id"] for other in prior if any(root[k] == other.get(k) for k in ids)
                 or max(math.dist(start, other["start"]), math.dist(goal, other["goal"])) <= .65
                 or max(math.dist(start, other["goal"]), math.dist(goal, other["start"])) <= .65]

    atlas, top, bounds, height = (cycle.read(cycle.ROOT / auth[k][role])
                                  for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == top["identity"] == bounds["identity"] == height["identity"]
    assert height["observed_domain_complete"] and height["camera_certified"]
    assert height["domain"] == dict(base_z_min=.215, tilt_deg_max=1., joint_degrees=[1., 3., 1., 1., 1., 1., 1.])
    geo = {q["id"]: q for q in top["geometries"]}
    joints = {q["id"]: q for q in top["joints"]}
    geom_ids = [q["id"] for q in bounds["rows"]]
    assert len(geom_ids) == len(geo) == 26 and set(geo) == set(geom_ids)
    stored = {q["id"]: q for q in height["conditional_heights"]}
    cert = {i: conditional_height(geo[i], joints, audit) for i in stored}
    assert cert == stored
    pads = np.asarray([reference.tilt_pad(geo[i], joints, 1., audit) for i in geom_ids])[:, None]
    body_lo = np.asarray([q["lower_m"] for q in bounds["rows"]]) - pads
    body_hi = np.asarray([q["upper_m"] for q in bounds["rows"]]) + pads
    obs = reference.layout(root, atlas)
    name = root["obstacle"]
    wall = obs[name]
    x, y, _ = wall["position"]
    hx, hy, _ = wall["size"]
    entry, exit_ = x - hx - body_hi[:, 0].max(), x + hx - body_lo[:, 0].min()
    sweeps = dict(nominal=(body_lo + start, body_hi + goal),
                  crossing=(body_lo + [entry, 4.07], body_hi + [exit_, 4.43]),
                  terminal=(body_lo + terminal - [0., .18], body_hi + beyond + [0., .18]))
    lower, upper = map(np.array, (root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]))
    field = reference.geometry.lower(min(min((lo-lower).min(), (upper-hi).min()) for lo, hi in sweeps.values()))
    gap = reference.geometry.vehicle.straight.gap
    reference_gap, target_gap = (gap(lo[None], hi[None], obs, audit) for lo, hi in ((start, beyond), (goal, goal)))
    cross_rows = {}
    gaps = {}
    minima = {}
    disallowed = []
    for segment, (lo, hi) in sweeps.items():
        gaps[segment] = reference.geometry.vehicle.geometry_gaps(lo, hi, obs, geom_ids, guard, audit)
        minima[segment] = math.inf
        results = {}
        for other, per_geom in gaps[segment].items():
            shape = obs[other]
            ztop = shape["position"][2] + shape["size"][2 if shape["kind"] == "box" else 1]
            for i, value in per_geom.items():
                if value <= 0.:
                    vertical = round(cert[i]["floor_m"] - ztop - .01, 8) if i in cert else None
                    results.setdefault(other, []).append(dict(id=i, xy_m=value, top_m=ztop, vertical_reserve_m=vertical))
                    if vertical is not None and vertical >= 0. and other != name:
                        continue
                    disallowed.append([segment, other, i])
                minima[segment] = min(minima[segment], value)
        cross_rows[segment] = results
    packets = reference.observations(root, obs, guard, audit)
    returns = [p["first"][name] for p in packets]
    wall_gap = min(gaps["crossing"][name].values())
    wall_other = round(min(reference.geometry.cluster.solid_gap(wall, other, audit)
                           for k, other in obs.items() if k != name) - 1e-6, 9)
    wall_boundary = min(x-hx-lower[0], y-hy-lower[1], upper[0]-x-hx, upper[1]-y-hy)
    gates = dict(route=all(w["margin_m"] >= .65 for w in witnesses.values()),
                 identity=not conflicts and not match["exact"] and not match["joint_near"],
                 full_body=not disallowed and min(minima.values()) > 0.,
                 cross_wall_gap=wall_gap > 0. and start[0] < entry < exit_ < goal[0],
                 wall_separation=min(wall_other, wall_boundary) > 0.,
                 field=field >= .30, reference=reference_gap >= .30, target=target_gap >= .50,
                 early_seen=returns[0] is not None and sum(r is not None for r in returns) >= 3)
    gates = {key: bool(value) for key, value in gates.items()}
    return dict(state="STAGE_NORTH_RANK11_WALL_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, admit="conditioned",
                witnesses=witnesses, coverage_records=92, coverage_boxes=len(boxes), appended=sources,
                closed_matches=conflicts, evaluation_match=match, obstacle_projection_overlap=cross_rows,
                unqualified_overlaps=disallowed, conditional_heights=list(cert.values()), planar_gaps=gaps,
                minimum_conditional_gaps_m=minima, wall_cross_reference_m=[round(entry, 9), round(exit_, 9)],
                wall_gap_m=wall_gap, wall_other_m=wall_other, field_m=field,
                reference_m=reference_gap, target_m=target_gap, new_obstacle_xyz=wall["position"],
                early_right_returns=[dict(distance_m=value[0], ray=value[1]) if value else None for value in returns],
                packets=packets, native=0, native_initializations=0, native_physics_steps=0, optimizer_steps=0)


def zero_solve(auth, role):
    _, run = files("zero_step")
    observations = {}
    original_open = zero.open_training_session
    static = cycle.read(cycle.ROOT / auth["static"][role])

    def open_session(*args, **kwargs):
        result = original_open(*args, **kwargs)
        session = result[0]
        poses, goals, clocks = session.w.get(session.env)
        observations.update(poses=np.asarray(poses).tolist(), goals=np.asarray(goals).tolist(),
                            clocks=np.asarray(clocks).tolist())
        env, model = session.env, session.env.model
        topology = cycle.read(cycle.ROOT / auth["topology"][role])
        for spec in topology["geometries"]:
            index = spec["id"]
            assert int(model.geom_bodyid[index]) == spec["body"]
            assert int(model.geom_type[index]) == spec["type"]
            assert [int(model.geom_contype[index]), int(model.geom_conaffinity[index])] == spec["masks"]
            np.testing.assert_allclose(model.geom_size[index], spec["size_m"], rtol=0., atol=1e-9)
        assert len(session.initial) == 203 and session.steps == 0
        return result

    def contact_controls(env, wall, engine):
        model, actual = env.model, env.data
        floor, = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == 0
                  and int(model.geom_type[i]) == engine.mjtGeom.mjGEOM_PLANE
                  and (model.geom_contype[i] or model.geom_conaffinity[i])]
        assert model.geom_type[floor] == engine.mjtGeom.mjGEOM_PLANE
        wheels = {i for i in range(model.ngeom)
                  if model.body(int(model.geom_bodyid[i])).name.endswith("_wheel")
                  and (model.geom_contype[i] or model.geom_conaffinity[i])}
        pairs = lambda data: sorted({tuple(sorted((int(c.geom1), int(c.geom2)))) for c in data.contact[:data.ncon]})
        supports = {i for i in wheels if tuple(sorted((i, floor))) in pairs(actual)}
        obstacles = {model.geom(k).id for k in cycle.read(cycle.ROOT / auth["geometry"][role])["obstacles"]}
        robot = {i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in env.robot_body_ids}
        probes = []
        for y in (4.07, 2.85):
            scratch = engine.MjData(model)
            scratch.qpos[:] = actual.qpos
            scratch.qpos[:2] = (-1.30, y)
            engine.mj_fwdPosition(model, scratch)
            assert scratch.time == actual.time == 0.
            contacts = [list(p) for p in pairs(scratch) if set(p) & obstacles and set(p) & robot]
            probes.append(dict(y=y, obstacle_contacts=contacts))
        chassis = model.geom("chassis_collision").id
        box_hit = list(sorted((chassis, wall))) in probes[1]["obstacle_contacts"]
        return dict(all_wheels_supported=len(wheels) == 4 and supports == wheels, ground_id=floor,
                    ground_wheel_contacts=sorted(supports), box_robot_contacts=[chassis] if box_hit else [],
                    no_obstacle_at_clear_probe=not probes[0]["obstacle_contacts"], probes=probes)

    with patch.multiple(zero, RUN=run, open_training_session=open_session, contact_controls=contact_controls,
                        eval_registry=lambda a: cycle.read(cycle.ROOT / a["evaluation_ids"])["jobs"]):
        result = zero.solve(auth, role)
    expected = static["packets"][0]["beams"]
    result["gates"]["all_48_static_agreement"] = all(
        r["ray"] == i and r["predicted_surface"] == name and abs(r["measured_m"] - dist) <= 2e-6
        for r, (i, _, name, dist) in zip(result["rays"], expected, strict=True))
    result["gates"]["clear_wall_probe"] = result["contacts"]["no_obstacle_at_clear_probe"]
    result["gates"]["full_field_reserve"] = result["boundary_gap_m"] >= .30
    result["qualified"] = all(result["gates"].values())
    result["sensor_history"] = observations
    assert len(observations["poses"]) == len(observations["goals"]) == len(observations["clocks"]) == 4
    assert observations["clocks"] == [0.] * 4
    result["state"] = "STAGE_NORTH_RANK11_WALL_ZERO_STEP_AUDITED"
    return result


def describe(block, result, status):
    title = "静态资格" if block == "static" else "原生零步"
    if result is None:
        return f"# 第 11 格{title}缺测\n\n保留原执行记录。 [执行](EXECUTION.json)\n"
    failed = [gate for gate, passed in result["gates"].items() if not passed]
    qualification = "CLOSED_GATE_FAILURE" if failed else ("STATIC_PASS_PENDING_ZERO_STEP" if block == "static" else "ZERO_STEP_PASS")
    status["qualification_state"] = qualification
    detail = (f"早段 {result['witnesses']['early']['margin_m']:.6f} 米，同墙剖面净空 {result['wall_gap_m']:.6f} 米。"
              if block == "static" else f"实际全车场界余量 {result['boundary_gap_m']:.6f} 米。")
    if failed:
        doc, _ = files(block)
        cycle.write(doc / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), state=qualification, failed=failed))
    return (f"# 北侧第 11 格{title}\n\n"
            f"{len(result['gates']) - len(failed)}/{len(result['gates'])} 门通过。{detail}"
            f"失败门 {failed}。主冷一致，零物理步和学习。 [执行](EXECUTION.json)\n")


def main(block, entry):
    global ENTRY
    ENTRY = entry
    mode, = sys.argv[1:]
    doc, run = files(block)
    with patch.object(cycle, "READBACK", pair.volume.ENTRY):
        if mode == "register":
            register(block)
        elif mode == "close":
            cycle.close(doc, run, ENTRY, lambda result, status: describe(block, result, status))
        elif mode == "recover_backup":
            cycle.archive(doc, run, ENTRY, recovery=True)
        else:
            cycle.run_worker(doc, run, ENTRY, mode, static_solve if block == "static" else zero_solve)

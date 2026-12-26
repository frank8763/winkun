"""Compare the Stage field score with the physical floor and a west-only extension."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_training_space_separation as space

runner, core = space.runner, space.core
DOC = runner.DOC.with_name("west_extension_boundary_audit")
RUN = runner.RUN.with_name(DOC.name)


def ground_readback(env, mujoco, audit):
    model, data = env.model, env.data
    planes = [i for i, kind in enumerate(model.geom_type)
              if kind == mujoco.mjtGeom.mjGEOM_PLANE and model.geom_bodyid[i] == 0
              and (model.geom_contype[i] or model.geom_conaffinity[i])]
    geom, = planes
    name = model.geom(geom).name
    assert any(token in name.lower() for token in ("floor", "ground", "plane"))
    normal = data.geom_xmat[geom].reshape(3, 3)[:, 2]
    assert np.array_equal(normal, [0., 0., 1.])
    rows = []
    for x in (-6.75, -7.25, -8.25):
        origin = np.array([x, -4., 1.])
        direction = np.array([0., 0., -1.])
        hit = np.array([-1], dtype=np.int32)
        distance = float(mujoco.mj_ray(model, data, origin, direction, None, 1, -1, hit))
        expected = float((data.geom_xpos[geom] - origin) @ normal / (direction @ normal))
        position = origin + expected * direction - data.geom_xpos[geom]
        half = model.geom_size[geom, :2]
        within_rendered = bool(np.all((half <= 0.) | (abs(position[:2]) <= half)))
        assert (hit[0] == geom) == within_rendered
        if within_rendered:
            assert abs(distance - expected) <= 1e-12
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        scratch.qpos[:3] = [x, -4., .18]
        mujoco.mj_forward(model, scratch)
        assert scratch.time == data.time == 0.
        ground_pairs = set()
        for contact in scratch.contact[:scratch.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a == geom or b == geom:
                other = b if a == geom else a
                body = model.body(int(model.geom_bodyid[other])).name
                if body.endswith("_wheel"):
                    ground_pairs.add(other)
        assert ground_pairs
        rows.append(dict(x=x, rendered_plane_hit=within_rendered, ray_geom=int(hit[0]),
                         ray_distance_m=round(distance, 8), ground_wheel_contacts=sorted(ground_pairs)))
    return dict(geometry_id=geom, name=name, model_size=model.geom_size[geom].tolist(),
                world_z=round(float(data.geom_xpos[geom, 2]), 8), probes=rows)


def field_score():
    rows = []
    for x in (-6.75, -7., math.nextafter(-7., -math.inf), -8.25):
        sample = dict(end_flags=np.array([[0, 1, 0]]), max_xy=np.array([abs(x)]),
                      native_counts=np.array([1]), fork_integration=np.empty(0))
        original = core.score(sample)
        rows.append(dict(x=x, original_boundary=original["boundary"], original_safe=original["safe"],
                         extended_boundary=not -9. <= x <= 7.))
    assert [row["original_boundary"] for row in rows] == [False, False, True, True]
    assert not any(row["extended_boundary"] for row in rows)
    return rows


def extension(auth, atlas, role, audit, guard):
    previous = core.read(core.ROOT / auth["space_results"][role])
    assert previous["qualifying_tiles"] == 7 and previous["tracks"] == 38 and len(previous["cells"]) == 784
    tracks = [space.prior.route(item, audit) for item in auth["prior_paths"]]
    begins = np.concatenate([track[:-1] for track in tracks])
    ends = np.concatenate([track[1:] for track in tracks])
    edge = ends - begins
    length2 = np.einsum("ij,ij->i", edge, edge)
    obstacle = space.prior.occupied.scalar_clearance if audit else space.prior.occupied.clearance
    solids = [{name: entry} for name, entry in atlas.items()]
    rows = []
    for x in range(-4, 28):
        guard()
        for y in range(28):
            point = (np.asarray([x, y]) + .5) * space.CELL_METRES - 7.
            if x < 0:
                distances = space.segment_distances(point, begins, ends, edge, length2, audit)
                track_lower = space.lower(float(distances.min()))
                obstacle_lower = space.lower(min(obstacle(point, solid) for solid in solids))
            else:
                old = previous["cells"][x * 28 + y]
                assert old[:2] == [x, y]
                track_lower, obstacle_lower = old[2:4]
            boundary_lower = space.lower(min(point[0] + 9., 7. - point[0], 7. - abs(point[1])))
            rows.append([x, y, track_lower, obstacle_lower, boundary_lower])
    available = [(x, y) for x, y, route, obj, limit in rows if route >= .80 and min(obj, limit) >= .45]
    regions = space.regions(available)
    for item in regions:
        item["added_west_cells"] = sum(x < 0 for x, _ in item["cells"])
    return dict(qualifying_tiles=len(available), region_count=len(regions),
                regions=regions, cells=rows)


def solve(auth, role):
    def measure(env, mujoco, _prior, audit, guard):
        floor = ground_readback(env, mujoco, audit)
        obstacles = runner.front.inventory.geometry(env, mujoco, audit)
        grid = extension(auth, obstacles, role, audit, guard)
        return dict(floor=floor, field_score_controls=field_score(), extension=grid)

    with patch.object(runner, "measure", measure):
        result = runner.solve(auth, role)
    return dict(result, state="STAGE_WEST_EXTENSION_BOUNDARY_AUDITED")


if __name__ == "__main__":
    authorization = core.read(DOC / "AUTHORIZATION.json")
    role = sys.argv[1]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(authorization)
        else:
            core.write(RUN / f"{role}_result.json", solve(authorization, role))

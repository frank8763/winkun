"""Measure a stationary Stage vehicle's translated horizontal footprint."""

import argparse
from itertools import product
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_passage_identity as prior


core = prior.core
DOC = core.DOC / "south_inner_passage_footprint"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def halfwidths(model, data, geom, kind, audit):
    rotation = data.geom_xmat[geom].reshape(3, 3)[:2]
    size = model.geom_size[geom]
    shape = model.geom_type[geom]
    if shape == kind.mjGEOM_BOX:
        if audit:
            corners = np.asarray(list(product(*[(-d, d) for d in size])))
            return np.max(corners @ rotation.T, axis=0)
        return np.abs(rotation) @ size
    if shape == kind.mjGEOM_SPHERE:
        return np.full(2, size[0])
    if shape == kind.mjGEOM_ELLIPSOID:
        return np.asarray([math.hypot(*(axis * size)) for axis in rotation]) if audit else np.linalg.norm(rotation*size, axis=1)
    if shape in (kind.mjGEOM_CAPSULE, kind.mjGEOM_CYLINDER):
        axis = np.abs(rotation[:, 2])
        radial = 1.
        if shape == kind.mjGEOM_CYLINDER:
            radial = (np.asarray([math.hypot(*row[:2]) for row in rotation]) if audit
                      else np.sqrt(np.maximum(0, 1-axis*axis)))
        return size[0]*radial + size[1]*axis
    assert math.isfinite(model.geom_rbound[geom]) and model.geom_rbound[geom] > 0
    return np.full(2, model.geom_rbound[geom])


def footprint(env, mujoco, root, obstacles, audit):
    model, data = env.model, env.data
    motion = np.asarray(root["goal"]) - root["start"]
    indices = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in env.robot_body_ids and
               (model.geom_contype[i] or model.geom_conaffinity[i])]
    assert indices and np.isfinite(motion).all()
    widths = np.vstack([halfwidths(model, data, i, mujoco.mjtGeom, audit) for i in indices])
    assert np.isfinite(widths).all() and np.all(widths > 0)
    centers = data.geom_xpos[indices, :2]
    lower = centers - widths + np.minimum(0, motion)
    upper = centers + widths + np.maximum(0, motion)
    gaps = {"arena_boundary": float(min(np.min(7-upper), np.min(7+lower)))}
    for name, obstacle in obstacles.items():
        center = np.asarray(obstacle["position"][:2])
        if obstacle["kind"] == "box":
            assert obstacle["quaternion"] == [1.,0.,0.,0.]
            size = np.asarray(obstacle["size"][:2])
            delta = np.maximum(center-size-upper, lower-(center+size))
            values = np.linalg.norm(np.maximum(delta,0),axis=1) + np.minimum(np.max(delta,axis=1),0)
        else:
            assert obstacle["kind"] == "cylinder"
            delta = np.maximum(center-upper, lower-center)
            values = np.linalg.norm(np.maximum(delta,0),axis=1)-obstacle["size"][0]
        gaps[name] = round(float(values.min()),8)
    nearest = min(gaps,key=gaps.get)
    return dict(vehicle_geom_count=len(indices), minimum_obstacle=nearest,
                swept_planar_clearance_lower_m=round(gaps[nearest],8), clearances_m=gaps)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)
    guard = prior.make_guard(deadline-5,audit=True)
    root = core.read(prior.DOC / "ROOT.json")
    assert root["split"] == "training_only"
    geometry = prior.geometry
    measured = {}

    def inspect_geometry(env, mujoco, cold):
        obstacles = geometry(env,mujoco,cold)
        measured.update(footprint(env,mujoco,root,obstacles,cold))
        return obstacles

    folder = core.BASE_RUN / "training_geometry_inventory"
    baseline = core.read(folder / ("audit_result.json" if audit else "main_result.json"))
    with patch.multiple(prior,RUN=RUN,geometry=inspect_geometry):
        identity, lateral = prior.inspect_new_reset(auth,root,baseline,audit,guard,deadline)
    guard()
    return dict(state="SOUTH_INNER_PASSAGE_FOOTPRINT_MEASURED",reset=identity,footprint=measured,
                first_lateral_lidar_min_m=lateral,
                static_support=measured["swept_planar_clearance_lower_m"]>0 and max(lateral.values())<=1.,
                native_initializations=1,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth,args.audit))

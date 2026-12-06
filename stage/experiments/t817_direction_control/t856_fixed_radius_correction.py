"""Linear algebra and synthetic qualification for a bounded fixed-radius correction."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor


DOC = supervisor.ROOT / "stage/docs/day_20261206/t856_fixed_radius_correction"
RUN = supervisor.RUNS / "t817_direction_control/t856_fixed_radius_correction"
RELATIVE_RANK = 1e-8
EPS = np.finfo(np.float64).eps


def thin_svd(jacobian):
    jacobian = np.asarray(jacobian, dtype=np.float64)
    if jacobian.ndim != 2 or not min(jacobian.shape) or not np.isfinite(jacobian).all():
        raise ValueError("INVALID_JACOBIAN")
    left, singular, right = np.linalg.svd(jacobian, full_matrices=False)
    rank = int((singular > RELATIVE_RANK*singular[0]).sum())
    return left[:, :rank], singular[:rank], right[:rank]


def row_component(right, offset):
    return right.T @ (right @ offset)


def tangent_unit(offset, normal):
    tangent = offset-normal
    scale, length = math.hypot(*offset), math.hypot(*tangent)
    if not math.isfinite(length) or length <= 8*EPS*scale:
        raise ValueError("UNRESOLVED_TANGENT")
    return tangent/length


def remove_residual(frame, resid):
    left, singular, right = frame
    if resid.shape != (left.shape[0],) or not np.isfinite(resid).all():
        raise ValueError("INVALID_RESIDUAL")
    coefficients = left.T @ resid
    row_change = right.T @ (coefficients/singular)
    missing = resid-left @ coefficients
    if not np.isfinite(row_change).all() or not np.isfinite(missing).all():
        raise ValueError("NONFINITE_CORRECTION")
    return row_change, missing


def sphere_point(normal, tangent, radius):
    if normal.shape != tangent.shape or normal.ndim != 1 or not normal.size:
        raise ValueError("INVALID_GEOMETRY_SHAPE")
    normal_length = math.hypot(*normal)
    if not math.isfinite(radius) or radius <= 0 or not math.isfinite(normal_length):
        raise ValueError("NONFINITE_GEOMETRY")
    if abs(math.hypot(*tangent)-1) > 64*EPS or not np.isfinite(tangent).all():
        raise ValueError("INVALID_TANGENT_NORM")
    if normal_length and abs(math.fsum((normal/normal_length)*tangent)) > 64*EPS:
        raise ValueError("ROW_TANGENT_NOT_ORTHOGONAL")
    relative_gap = (radius-normal_length)/radius
    if relative_gap <= 8*EPS:
        raise ValueError("NO_RESOLVED_RADIUS")
    tangent_length = radius*math.sqrt(relative_gap*(1+normal_length/radius))
    point = normal+tangent_length*tangent
    if not np.isfinite(point).all() or abs(math.hypot(*point)/radius-1) > 128*EPS:
        raise ValueError("RADIUS_RECONSTRUCTION_FAILED")
    return point


def check_rejection(compute, expected):
    try:
        compute()
    except ValueError as exc:
        assert str(exc) == expected
        return {"rejection": expected}
    raise AssertionError(f"Expected {expected}")


def qualification():
    e1 = np.array([1., 0.])
    e2 = np.array([0., 1.])
    normal = np.array([0., .6])
    assert np.array_equal(sphere_point(normal, e1, 1.), np.array([.8, .6]))

    frame = thin_svd(np.array([[0., 1.], [0., 2.], [0., 0.]]))
    rank_correction, left = remove_residual(frame, np.array([.2, .4, .125]))
    np.testing.assert_allclose(rank_correction, [0., .2], atol=2e-16, rtol=0)
    np.testing.assert_allclose(left, [0., 0., .125], atol=2e-16, rtol=0)
    assert frame[1].size == 1
    absent = thin_svd(np.zeros((2, 2)))
    zero_change, zero_left = remove_residual(absent, e1)
    assert absent[1].size == 0 and np.array_equal(zero_change, [0., 0.])
    assert np.array_equal(zero_left, e1)

    radius = 0.00028476769164582845
    shift = np.nextafter(np.float32(.5), np.float32(1.))
    anchor = (.5+float(shift))*.5-2e-10
    row = thin_svd(np.array([[0., 1.]]))
    tangent = tangent_unit(e1*radius, row_component(row[2], e1*radius))
    current = tangent*radius
    c = np.zeros(2)

    def mean(point):
        return anchor+point[1]+.06*point[0]**2

    values = [mean(current)]
    for _ in range(2):
        correction, unresolved = remove_residual(row, np.array([mean(current)-anchor]))
        assert unresolved.item() == 0
        c -= correction
        current = sphere_point(c, tangent, radius)
        values.append(mean(current))
    assert np.float32(values[0]) != np.float32(anchor)
    assert np.float32(values[-1]) == np.float32(anchor)
    assert abs(values[-1]-anchor) <= np.spacing(anchor)

    return dict(
        exact_radius=dict(point=sphere_point(normal, e1, 1.).tolist()),
        nonlinear_boundary=dict(raw=values, baseline=anchor, final_radius=math.hypot(*current)),
        rank_deficient=dict(rank=frame[1].size, correction=rank_correction.tolist(), retained_error=left.tolist()),
        rank_zero=dict(unresolved=zero_left.tolist()),
        full_radius=check_rejection(lambda: sphere_point(e2, e1, 1.), "NO_RESOLVED_RADIUS"),
        near_radius=check_rejection(lambda: sphere_point(e2*np.nextafter(1., 0.), e1, 1.),
                                    "NO_RESOLVED_RADIUS"),
        outside_radius=check_rejection(lambda: sphere_point(1.01*e2, e1, 1.), "NO_RESOLVED_RADIUS"),
        nonfinite=check_rejection(lambda: sphere_point(np.array([0., np.nan]), e1, 1.), "NONFINITE_GEOMETRY"),
        unresolved_tangent=check_rejection(lambda: tangent_unit(e2, e2), "UNRESOLVED_TANGENT"),
        wrong_subspaces=check_rejection(lambda: sphere_point(.6*e1, e1, 1.),
                                        "ROW_TANGENT_NOT_ORTHOGONAL"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = json.loads((DOC/"AUTHORIZATION.json").read_bytes())
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
        return
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    cases = qualification()
    supervisor.check_resources()
    assert len(cases) == auth["synthetic_cases"]
    result = dict(state="FIXED_RADIUS_SYNTHETIC_QUALIFIED", cases=cases,
                  native_physics_steps=0, optimizer_steps=0,
                  duration_contract=dict(native=0, physics=0, commands=0, cases=len(cases)),
                  elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolation)
    role = "audit" if args.audit else "main"
    with (RUN/f"{role}_result.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

"""Audit the measured turn in the two archived north-wall approach episodes."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


DOC = core.DOC / "measured_curvature"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
START, STOP = 261, 287


def read_record(source, scene):
    path = core.ROOT / source["path"]
    assert core.sha(path.read_bytes()) == source["sha256"]
    with np.load(path, allow_pickle=False) as raw:
        record = dict(raw)
    assert record["scene"].item() == scene
    assert len(record["actions"]) == 347 and int(record["native_counts"].sum()) == 34697
    assert record["end_flags"][-1].tolist() == [0, 0, 1] and not record["end_flags"][:-1].any()
    assert record["max_xy"].max() <= 7.
    assert core.same(record["poses"][1:], record["next_poses"][:-1])
    assert (record["native_counts"][START:STOP] == 100).all()
    return record


def relative_chord(before, after, axle_offset, audit):
    x, y, yaw = before
    nx, ny, next_yaw = after
    angle = math.remainder(next_yaw-yaw, math.tau)
    half_angle = .5*angle
    if audit:
        dx, dy = nx-x, ny-y
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rear_x = cosine*dx + sine*dy - axle_offset*(math.cos(angle)-1.)
        rear_y = -sine*dx + cosine*dy - axle_offset*math.sin(angle)
        middle = half_angle
    else:
        rear_x = (nx-axle_offset*math.cos(next_yaw)) - (x-axle_offset*math.cos(yaw))
        rear_y = (ny-axle_offset*math.sin(next_yaw)) - (y-axle_offset*math.sin(yaw))
        middle = yaw+half_angle
    cosine, sine = math.cos(middle), math.sin(middle)
    forward = cosine*rear_x + sine*rear_y
    lateral = -sine*rear_x + cosine*rear_y
    chord = math.hypot(forward,lateral)
    arc = math.copysign(chord,forward)
    if abs(half_angle)>1e-8:
        arc *= half_angle / math.sin(half_angle)
    return angle,chord,arc,lateral


def report(record, shape, audit):
    axle = shape["axle_m"]
    offset = shape["rear_to_target_reference_m"]
    max_angle = shape["center_steer_limit_rad"]
    rows, totals = [], []
    for i in range(START,STOP):
        yaw, chord, arc, lateral = relative_chord(record["poses"][i],record["next_poses"][i],offset,audit)
        assert arc > 0.
        command = float(record["actions"][i,1])
        nominal = math.tan(max_angle*command)/axle
        expected = nominal*arc
        totals.append((yaw,arc,expected,lateral))
        rows.append(dict(decision=i, steer=round(command,9), yaw_deg=round(math.degrees(yaw),8),
                         chord_m=round(chord,9), arc_m=round(arc,9), lateral_chord_m=round(lateral,9),
                         realized_curvature=round(yaw/arc,9), nominal_curvature=round(nominal,9)))
    yaw,arc,nominal_yaw = (math.fsum(x[axis] for x in totals) for axis in range(3))
    x,y,heading = record["next_poses"][STOP-1]
    dx,dy = record["goal"]-[x,y]
    bearing = math.remainder(math.atan2(dy,dx)-heading,math.tau)
    return dict(rows=rows, elapsed_physics_seconds=5.2, actual_yaw_deg=round(math.degrees(yaw),8),
                nominal_yaw_deg=round(math.degrees(nominal_yaw),8), rear_arc_m=round(arc,9),
                effective_curvature=round(yaw/arc,9), nominal_average_curvature=round(nominal_yaw/arc,9),
                angular_realization_ratio=round(yaw/nominal_yaw,8),
                maximum_lateral_chord_m=round(max(abs(x[3]) for x in totals),9),
                exit_goal_distance_m=round(math.hypot(dx,dy),8),
                exit_goal_bearing_deg=round(math.degrees(bearing),8),
                terminal="timeout", archive_physics_steps=34697)


def solve(auth,audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    assert auth["window"] == [START,STOP] and auth["physics_step_seconds"] == .002
    shape = core.read(core.BASE_RUN/"terminal_geometry/main_result.json")["shape"]
    records = [read_record(source,shape["scene_sha256"]) for source in auth["sources"]]
    first, second = records
    for key in ("initial_native_integration", "goal"):
        assert core.same(first[key],second[key])
    for key in ("hold_hash","actions","poses","states"):
        assert core.same(first[key][:START],second[key][:START])
    for key in ("poses","states"):
        assert core.same(first[key][START],second[key][START])
    assert core.same(second["actions"][START:STOP,1],np.full(STOP-START,auth["intervention_steer"],dtype=np.float32))
    # Positive controls check the no-slip straight and constant-arc limits.
    theta, radius = -.2, 2.
    straight = relative_chord((0.,0.,0.),(.1,0.,0.),0.,audit)
    turn = relative_chord((0.,0.,0.),(-radius*math.sin(theta),radius*(math.cos(theta)-1.),theta),0.,audit)
    assert math.isclose(straight[2],.1,abs_tol=1e-14) and abs(straight[3])<1e-14
    assert math.isclose(turn[2],.4,abs_tol=1e-14) and abs(turn[3])<1e-14
    SUPERVISOR.check_resources()
    results = {source["role"]:report(record,shape,audit) for source,record in zip(auth["sources"],records,strict=True)}
    assert time.monotonic()-start < limit
    return dict(state="FIXED_NATIVE_STEER_WINDOW_CURVATURE_AUDITED", results=results,
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-start,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))

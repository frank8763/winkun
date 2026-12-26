"""Audit the newer archives against an already qualified Stage training source."""

import math
import os
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_transverse_box_tip as prior

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("southwest_transverse_box_tip_lineage")
RUN = runner.RUN.with_name(DOC.name)
ROW = struct.Struct("<20d")
KEYS = ("id", "family", "parent_reset", "goal_lineage", "seed")


def lower(distance):
    return math.floor((distance - 1e-6)*1e6)/1e6


def route_bound(source, ceiling, audit):
    reset = core.read(core.ROOT / source["root"])
    assert reset["split"] == "training_only"
    steps, flags = source["physics"], source["flags"]
    data = (core.ROOT / source["path"]).read_bytes()
    if audit:
        ymin = reset["start"][1]
        count = 0
        for count, values in enumerate(ROW.iter_unpack(data), 1):
            assert values[0]==count and all(map(math.isfinite, values))
            assert list(values[16:]) == (flags if count==steps else [0,0,0,0])
            ymin = min(ymin, values[3])
        assert count==steps
    else:
        values = np.frombuffer(data,dtype="<f8").reshape(-1,20)
        assert len(values)==steps and np.isfinite(values).all()
        assert np.array_equal(values[:,0],np.arange(1,steps+1))
        assert not values[:-1,16:].any() and values[-1,16:].tolist()==flags
        ymin = min(float(values[:,3].min()),reset["start"][1])
    return dict(path=source["path"], steps=steps, min_y_m=round(ymin,8), separation_lower_m=lower(ymin-ceiling))


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    audit = role=="audit"
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    root = core.read(core.ROOT / auth["root"])
    original = core.read(core.ROOT / auth["original_results"][role])
    assert root["split"]=="training_only" and original["root"]==root["id"]
    assert original["static_qualified"] and original["admit"]=="conditioned"
    forward,lateral = np.asarray(root["goal"])-root["start"]
    offset = core.read(core.ROOT / auth["turn_shape"][role])["shape"]["rear_to_target_reference_m"]
    assert root["start_yaw_rad"]==0. and min(forward,lateral,offset)>0.
    radius = float((forward**2 + lateral**2 + 2*offset*forward)/(2*lateral))
    angle = math.atan2(forward+offset,radius-lateral)-math.atan2(offset,radius)
    assert 0.<angle<math.pi/2 and round(radius,8)==original["rear_radius_m"]
    endpoint = np.asarray(root["start"])+prior.local_arc(radius,offset,np.array([angle]),audit)[0]
    np.testing.assert_allclose(endpoint,root["goal"],rtol=0.,atol=1e-10)
    # y'(theta) = radius*sin(theta) + offset*cos(theta) is positive on this arc.
    ceiling = root["goal"][1]
    archives = []
    for source in auth["sources"]:
        guard()
        archives.append(route_bound(source,ceiling,audit))
    assert len(archives)==4
    additions = []
    for path in auth["additional_root_files"]:
        item = core.read(core.ROOT/path)
        assert item["split"]=="training_only"
        meta = [k for k in KEYS if item[k]==root[k]]
        start = lower(math.dist(root["start"],item["start"]))
        goal = lower(math.dist(root["goal"],item["goal"]))
        additions.append(dict(root=item["id"],matching_fields=meta,start_lower_m=start,goal_lower_m=goal))
    assert len(additions)==4
    gates = dict(route=all(row["separation_lower_m"]>=.65 for row in archives),
                 lineage=all(not row["matching_fields"] and min(row["start_lower_m"],row["goal_lower_m"])>=.65
                             for row in additions))
    guard()
    return dict(state="STAGE_SOUTHWEST_TRANSVERSE_BOX_TIP_LINEAGE_AUDITED",root=root["id"],gates=gates,
                qualified=all(gates.values()),arc_max_y_m=ceiling,route=archives,identity=additions,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))

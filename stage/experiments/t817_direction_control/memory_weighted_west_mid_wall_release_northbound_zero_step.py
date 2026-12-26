"""Audit the reset of the fixed west-mid side-wall Stage layout."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_northwest_corner_box_departure_zero_step as original
import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as translation

runner, core, field = original.runner, original.core, original.field
DOC = runner.DOC.with_name("west_mid_wall_release_northbound_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER, UPPER = (-9.,-7.), (7.,7.)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    name = root["obstacle"]
    layout = dict(root, obstacles={name:dict(xy=root["obstacle_xy"],kind="box")})
    with patch.multiple(translation,LOWER=LOWER,UPPER=UPPER):
        session,before,old,moved = translation.open_training_session(
            session_type,worker,job,layout,guard,charge,audit)
    try:
        bvh = translation.matching_leaves(session.env,(name,))
        return session,before,old[name],moved[name],bvh
    except BaseException:
        session.close()
        raise


def solve(auth, role):
    read = core.read
    root = read(core.ROOT/auth["root_file"])
    atlas = read(core.ROOT/auth["geometry"][role])
    static_path = core.ROOT/auth["static"][role]
    obstacle = root["obstacle"]

    def read_static(path):
        result = read(path)
        if path == static_path:
            assert result["static_qualified"] and result["admit"]=="full"
            beam,m = result["echoes"][0][obstacle]
            xyz = [*root["obstacle_xy"],atlas["obstacles"][obstacle]["position"][2]]
            return dict(result,new_obstacle_xyz=xyz,early_right_returns=[dict(ray=beam,distance_m=m)])
        return result

    with patch.multiple(original,RUN=RUN,open_training_session=open_training_session), patch.object(core,"read",read_static):
        result = original.solve(auth,role)
    with patch.multiple(translation,LOWER=LOWER,UPPER=UPPER):
        boundary = translation.boundary_controls(role=="audit")
    result["gates"]["boundary"] = result["boundary_gap_m"] >= .30
    result.update(state="STAGE_WEST_MID_WALL_RELEASE_NORTHBOUND_ZERO_AUDITED",
                  qualified=all(result["gates"].values()),boundary_scoring=boundary)
    return result


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))

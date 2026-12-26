"""Read the same Stage evidence with the correct primitive for direct ray checks."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_south_opposed_box_post_terminal_progress_diagnostic as base
from memory_weighted_north_suffix_ray_transition import ray_box, ray_cylinder
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = base.runner, base.core
DOC = runner.DOC.with_name(base.DOC.name+"_recovery")
RUN = runner.RUN.with_name(DOC.name)
BASE_ECHO = base.lidar.echo_packets


def echo(poses, packets, obstacles, surface, audit, engine, guard):
    fn = {"box":ray_box,"cylinder":ray_cylinder}[obstacles[surface]["kind"]]
    with patch.object(base.lidar,"ray_cylinder",fn):
        return BASE_ECHO(poses,packets,obstacles,surface,audit,engine,guard)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()),patch.object(
        base,"RUN",RUN,
    ),patch.object(base.lidar,"echo_packets",echo):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json",base.solve(auth,role))

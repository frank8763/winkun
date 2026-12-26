"""Compare actual terminal progress in six admitted Stage archives."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_apron_southbound_post_release_diagnostic as lidar
import memory_weighted_goal_reapproach_archive_screen as events_module
import memory_weighted_north_band_terminal_approach as terminal
import memory_weighted_vehicle_envelope as runner
from memory_weighted_parallel_stage_pause import pause_on_overlap

core = runner.core
DOC = runner.DOC.with_name("south_opposed_box_post_terminal_progress_diagnostic")
RUN = runner.RUN.with_name(DOC.name)


def first(mask,audit,start=0):
    if audit:
        return next((i for i,v in enumerate(mask[start:],start) if v),None)
    matches = np.flatnonzero(mask[start:])
    return start+int(matches[0]) if len(matches) else None


def inspect(source,auth,role,guard):
    audit = role=="audit"
    prior = terminal.inspect(source,guard,audit)
    folder = (core.ROOT/source["account"]).parent
    root = core.read(core.ROOT/source["root"])
    initial = core.read(folder/"ATTEMPT.json")["reset"]
    assert initial==source["reset"] and initial["goal_xy"]==root["goal"] and initial["native_steps"]==0
    raw = np.fromfile(core.ROOT/source["telemetry"],dtype="<f8").reshape(-1,20)
    with np.load(core.ROOT/source["commands"],allow_pickle=False) as data:
        actions,starts,packets = (data[k] for k in ("commands","start_steps","packets"))
    assert packets.shape==(len(actions),120) and np.isfinite(packets).all()
    assert core.sha(packets[0].tobytes())==initial["initial120_sha256"]
    np.testing.assert_array_equal(packets[1:,117:119],actions[:-1])
    positions = np.vstack((root["start"],raw[:,2:4]))
    goal = np.asarray(root["goal"])
    lo,hi = (root["field_xy_m"][k] for k in ("lower","upper"))
    assert np.all(positions>=lo) and np.all(positions<=hi)
    dx,dy = (goal-positions).T
    if audit:
        dist = np.array([math.hypot(x,y) for x,y in zip(dx,dy,strict=True)])
        q = raw[:,5:9]
        forward = np.asarray([(w*w+x*x-y*y-z*z,2.*(w*z+x*y)) for w,x,y,z in q])
        yaw = np.asarray([math.atan2(y,x) for x,y in forward])
        calculator = events_module.scalar_events
    else:
        dist = np.hypot(dx,dy)
        w,x,y,z = raw[:,5:9].T
        yaw = np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z))
        calculator = events_module.vector_events
    yaw = np.r_[initial["actual_execution_pose"][2],yaw]
    target = np.arctan2(dy,dx)
    body = np.arctan2(np.sin(target-yaw),np.cos(target-yaw))
    events = calculator(dist,.15)
    entry,near = events["entry"],events["near"]
    assert entry and near and entry<near
    assert entry==prior["bands"]["1.3"]["first_step"] and near==prior["bands"]["0.65"]["first_step"]
    nearest = int(dist.argmin())
    assert nearest==prior["nearest_step"]
    target_behind = first(np.abs(body)>=math.pi/2,audit,entry)
    changes = dist[near+500:]-dist[near:-500]
    reversal = first(changes>=0.,audit)
    events.update(nearest=nearest,terminal=len(raw),target_behind=target_behind,
                  no_net_approach_1s=None if reversal is None else near+500+reversal)

    def stamp(index):
        if index is None:
            return None
        index = int(index)
        dx100,dy100 = positions[index]-positions[max(0,index-100)]
        motion = math.hypot(dx100,dy100)
        course = None if motion<=1e-6 else math.remainder(float(target[index])-math.atan2(dy100,dx100),math.tau)
        hold = max(0,int(starts.searchsorted(index,side="left"))-1)
        return dict(step=index,distance_m=round(float(dist[index]),6),
                    body_target_deg=round(math.degrees(float(body[index])),5),
                    course_target_deg=None if course is None else round(math.degrees(course),5),
                    traveled_chord_100_m=round(motion,6),
                    radial_change_100_m=round(float(dist[index]-dist[max(0,index-100)]),6),
                    held_since=int(starts[hold]),actual_command=actions[hold].tolist())

    result = dict(root=root["id"],branch=source["branch"],outcome=source["outcome"],physics=len(raw),
                  event={key:stamp(value) for key,value in events.items()},
                  worst_near_1s_change_m=round(float(max(changes)),6))
    if source["outcome"]=="timeout":
        shapes = core.read(core.ROOT/auth["geometry"][role])["obstacles"]
        for name,move in root["obstacles"].items():
            assert shapes[name]["kind"]==move["kind"]
            shapes[name]["position"][:2]=move["xy"]
        poses = np.column_stack((positions,yaw))
        engine = None
        if not audit:
            import mujoco as engine
        a,b = root["obstacles"]
        left = lidar.echo_packets(poses[starts],packets,shapes,a,audit,engine,guard)
        right = lidar.echo_packets(poses[starts],packets,shapes,b,audit,engine,guard)
        absent = [r["state"]==s["state"]=="absent" for r,s in zip(left,right,strict=True)]
        index = next((i for i in range(len(absent)-3) if all(absent[i:i+4])),None)
        near_packet = int(starts.searchsorted(near,side="right"))-1
        result["echo"] = dict(four_absent_packets=None if index is None else starts[index:index+4].tolist(),
                              near_packet_step=int(starts[near_packet]),
                              near_packet_returns={a:left[near_packet],b:right[near_packet]},
                              unknown_beams=sum(len(r["unknown_beams"]) for r in left),
                              last_seen_at_or_before_near={
                                  name:max((int(step) for step,packet in zip(starts[:near_packet+1],
                                       track[:near_packet+1],strict=True) if packet["state"]=="seen"),default=None)
                                  for name,track in ((a,left),(b,right))})
    guard()
    return result


def solve(auth,role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    outcomes = [inspect(source,auth,role,guard) for source in auth["sources"]]
    assert sum(r["physics"] for r in outcomes)==113807 and len(outcomes)==6
    registry = core.read(core.ROOT/auth["prior_registry"][role])["archive_registry"]
    closed = core.read(core.ROOT/auth["south_closed_root"])
    assert len(registry["routes"])==60 and closed["id"]==outcomes[0]["root"]==outcomes[1]["root"]
    for source in auth["sources"][:2]:
        path = source["telemetry"]
        registry["routes"].append(dict(path=path,sha256=auth["inputs_sha256"][path],
                                       method="physics_box",exclusion_only=False,outcome="timeout"))
    assert len({r["path"] for r in registry["routes"]})==62 and sum(r["exclusion_only"] for r in registry["routes"])==7
    registry["south_closed_root"] = closed
    guard()
    return dict(state="STAGE_SOUTH_OPPOSED_BOX_POST_TERMINAL_PROGRESS_AUDITED",outcomes=outcomes,
                archive_registry=registry,native_initializations=0,native=0,native_physics_steps=0,
                model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json",solve(auth,role))

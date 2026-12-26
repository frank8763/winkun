"""Evaluate a fixed goal-by-LiDAR reflection factorial on one archived first packet."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_first_goal_response as before
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "first_goal_lidar_reflection"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
FIELDS = np.r_[0:48,59:64,64:72,76:84,88:96,100:108]
KEEP = np.setdiff1d(np.arange(120),FIELDS)


def lidar_fields(lidar, audit):
    sectors = np.array([float(np.mean(chunk)) for chunk in np.array_split(lidar,8)],dtype=np.float32)
    angles = np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32)
    front = math.radians(22.5)
    limit = math.radians(110.)
    if audit:
        items = (lidar, [x for x,d in zip(lidar,angles,strict=True) if abs(d)<=front],
                 [x for x,d in zip(lidar,angles,strict=True) if front<d<=limit],
                 [x for x,d in zip(lidar,angles,strict=True) if -limit<=d< -front])
        minima = [float(min(data)) for data in items]
    else:
        masks = (np.ones(48,dtype=bool),np.abs(angles)<=front,(angles>front)&(angles<=limit),
                 (angles< -front)&(angles>=-limit))
        minima = [float(lidar[mask].min()) for mask in masks]
    return np.asarray([*minima,float(np.mean(lidar))],dtype=np.float32),sectors


def reflect(packet,audit):
    assert packet.shape==(120,)
    original_clearance,original_sectors = lidar_fields(packet[:48],audit)
    assert core.same(packet[59:64],original_clearance)
    assert all(core.same(packet[i:i+8],original_sectors) for i in (64,76,88,100))
    result=packet.copy()
    result[:48]=packet[:48][::-1]
    clearance,sectors = lidar_fields(result[:48],audit)
    result[59:64]=clearance
    for i in (64,76,88,100):
        result[i:i+8]=sectors
    assert core.same(result[KEEP],packet[KEEP])
    assert core.same(result[59:63],packet[[59,60,62,61]])
    np.testing.assert_allclose(sectors,original_sectors[::-1],atol=2e-7,rtol=0.)
    assert abs(float(result[63])-float(packet[63]))<=2e-7
    return result


def solve(auth,audit):
    isolation=SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started=time.monotonic()
    limit=auth["audit_limit_s" if audit else "main_limit_s"]
    guard=make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    from g_seed0_pressure import modules

    _,logic,_,_=modules()
    pin=core.read(core.DOC/"archived_right_turn_goal/NEXT_INPUT_PIN.json")
    reference=core.read(before.RUN/"main_result.json")
    original,_=before.archives(pin)
    mirrored=original.copy()
    changed=reference["changed_indices"]
    assert tuple(changed)==(49,52,73,85,97,109) and set(changed)<=set(before.GOAL_FIELDS)
    mirrored[changed]=-mirrored[changed]
    assert core.sha(original.tobytes())==reference["resets"][0]["initial120_sha256"]
    assert core.sha(mirrored.tobytes())==reference["resets"][1]["initial120_sha256"]
    actors=core.load_models(logic,auth)[:2]
    cells=[original,mirrored,reflect(original,audit),reflect(mirrored,audit)]
    assert not core.same(cells[0],cells[2]) and not core.same(cells[1],cells[3])
    measured=before.observe(logic,actors,[(None,packet) for packet in cells],audit,guard)
    rows=[]
    for i,label in enumerate(("T501","T786")):
        raw_right,raw_left,refl_right,refl_left=(command[i].tolist() for command in measured)
        assert raw_right==reference["commands"][i]["right"] and raw_left==reference["commands"][i]["left"]
        raw_gap=abs(raw_left[1])-abs(raw_right[1])
        refl_gap=abs(refl_left[1])-abs(refl_right[1])
        rows.append(dict(policy=label,recorded_lidar_right=raw_right,recorded_lidar_left=raw_left,
                         reflected_lidar_right=refl_right,reflected_lidar_left=refl_left,
                         recorded_abs_left_minus_right=raw_gap,reflected_abs_left_minus_right=refl_gap,
                         absolute_gap_changed_sign=raw_gap*refl_gap<0.,
                         right_reflection_steer_delta=refl_right[1]-raw_right[1],
                         left_reflection_steer_delta=refl_left[1]-raw_left[1]))
    guard()
    return dict(state="FIRST_GOAL_LIDAR_REFLECTION_MEASURED",commands=rows,
                packet_hashes=[core.sha(p.tobytes()) for p in cells],
                native=0,native_physics_steps=0,native_initializations=0,optimizer_steps=0,
                effective_endpoint_forward_calls=8,elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))

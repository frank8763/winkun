"""Bounded zero-integration admission for reversed T502 chords; no policy calls."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import copy
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback

import numpy as np
import t895_open_side as side

base, fixed, leases, core = side.base, side.fixed, side.leases, side.core
ENTRY = Path(__file__).resolve()
PROTOCOL = base.DOC / "T904_REVERSE_CHORD_PROTOCOL.md"
AUTH = base.DOC / "T904_NATIVE_ZERO_AUTHORIZATION.json"
OUT = fixed.RUNS / "t904_reverse_native_zero"
INVENTORY = base.BASE / "training_geometry_inventory"


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def register():
    assert not AUTH.exists() and not OUT.exists()
    assert os.sched_getaffinity(0) <= leases.resource_sample()[0]
    source = side.read(side.DESIGN)
    old = fixed.RUNS / "t904_reverse_chord_zero/LOCAL_READBACK.json"
    for row in side.read(old)["members"]:
        assert fixed.sha(fixed.ROOT / row["path"]) == row["sha256"]
    pins = dict(source["inputs"])
    for p in (ENTRY, PROTOCOL, side.DESIGN, side.ENTRY, old, INVENTORY / "main_result.json",
              INVENTORY / "audit_result.json", Path(core.rr.__file__), Path(leases.__file__),
              Path(base.window.__file__), Path(base.ref.__file__),
              ENTRY.with_name("memory_weighted_training_geometry_inventory.py")):
        pins[base.pin(p)] = fixed.sha(p)
    for row in side.read(old)["members"]:
        pins[row["path"]] = row["sha256"]
    motions = {r["id"]: r["motion"] for b in base.window.BLOCKS for r in base.window.configuration(b)[1]}
    cards = {}
    for i in range(8):
        source_id = f"t502_field_sector{i}_offset3"
        oldcard = source["cards"][source_id]
        job = copy.deepcopy(oldcard["job"])
        x, y = job["fullfield_goal_xy"]
        target = job["fullfield_start_pose"][:2]
        job.pop("initial_contract")
        job["id"] = "t904_reverse_" + source_id
        job["fullfield_start_pose"] = [x, y, math.atan2(target[1]-y, target[0]-x)]
        job["fullfield_goal_xy"] = target
        assert abs(math.dist([x, y], target)-job["case"]["distance_m"]) <= 1e-12
        cards[job["id"]] = dict(source_task=source_id, job=job, motion=motions[source_id],
                                 expected_scene=oldcard["reset"]["scene_sha256"])
    leases.verify_inputs(dict(inputs=pins))
    write(AUTH, dict(inputs=pins, cards=cards, roles={"main":14,"audit":15}, resets_per_role=8,
                     physics=0, policy_calls=0, optimizer_updates=0, seconds_per_role=180,
                     pause_seconds=60, own_bytes=8*2**20, free_bytes=40*2**30))
    print(json.dumps(dict(state="REGISTERED_ZERO_ONLY", dependencies=len(pins), resets=16, physics=0)), flush=True)


def body_bounds(env):
    rows = []
    model, data = env.model, env.data
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) not in env.robot_body_ids:
            continue
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        kind, size = int(model.geom_type[i]), model.geom_size[i]
        axes = data.geom_xmat[i].reshape(3,3)
        if kind == 6:
            extent = np.abs(axes) @ size
        elif kind == 5:
            extent = size[0]*np.sqrt(np.maximum(0,1-axes[:,2]**2)) + size[1]*np.abs(axes[:,2])
        elif kind == 3:
            extent = size[0]+size[1]*np.abs(axes[:,2])
        elif kind == 2:
            extent = np.full(3,size[0])
        else:
            raise ValueError(f"Unsupported robot geometry {kind}")
        rows.append((data.geom_xpos[i]-extent,data.geom_xpos[i]+extent))
    assert rows
    lo, hi = np.min([r[0] for r in rows],axis=0), np.max([r[1] for r in rows],axis=0)
    return dict(min_xyz=lo.tolist(), max_xyz=hi.tolist(), geometries=len(rows),
                inside=bool(np.all(lo[:2] > -7.5) and np.all(hi[:2] < 7.5)))


def run(role):
    auth = side.read(AUTH)
    leases.verify_inputs(auth)
    cpu = auth["roles"][role]
    assert os.sched_getaffinity(0)=={cpu} and cpu in leases.resource_sample()[0]
    assert shutil.disk_usage(fixed.ROOT).free > auth["free_bytes"]
    OUT.mkdir(exist_ok=True)
    work = OUT/role
    work.mkdir()
    start = time.monotonic()
    paused = 0.
    def guard(*args, **kwargs):
        nonlocal paused
        assert time.monotonic()-start < auth["seconds_per_role"]
        while cpu not in leases.resource_sample()[0]:
            assert paused < auth["pause_seconds"] and time.monotonic()-start < auth["seconds_per_role"]
            time.sleep(.25)
            paused += .25
        assert os.sched_getaffinity(0)=={cpu}
    write(work/"START.json", dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),
                                  cpu=cpu,role=role,time=time.time(),resource_free=sorted(leases.resource_sample()[0])))
    checks = {}
    try:
        with ExitStack() as stack:
            lock = stack.enter_context((fixed.RUNS/".stage_writer.lock").open("a+b"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            write(work/"INPUT_CONTRACT.json",dict(tasks={}))
            sys.path.insert(0,str(base.ref.GEOMETRY.parent))
            sys.argv[:]=[str(ENTRY),"worker",work.name,str(cpu)]
            (work/f"LEASE_{cpu}.u8").write_bytes(bytes([cpu]))
            core.rr.folder=lambda n:work
            C,L,N,_=core.rr.live_bind(stack,cpu)
            C.OUT=C.DOC=work
            fixed.base.frozen_native_setup.install(None)
            import mujoco
            for name in ("mj_step","mj_step1","mj_step2"):
                stack.enter_context(patch.object(mujoco,name,base.core.forbid))
            stack.enter_context(patch.object(L.torch.nn.Module,"_call_impl",base.core.forbid))
            stack.enter_context(patch.object(L.torch.optim.Adam,"step",base.core.forbid))
            guard()
            N.start(cpu-8,time.time()+auth["seconds_per_role"])
            stack.callback(N.close)
            import memory_weighted_training_geometry_inventory as inventory
            expected=side.read(INVENTORY/"main_result.json")["obstacles"]
            assert expected == side.read(INVENTORY/"audit_result.json")["obstacles"]
            with patch.object(base.ref,"motion_xy",base.window.motion_xy):
                for key,card in auth["cards"].items():
                    guard()
                    state=N.worker
                    job=card["job"]
                    state["module"].ACTIVE=dict(state["original"],circle_shift_x_m=job["circle_shift_x_m"])
                    s=state["owner"].Session(job,state["native"],state["create"],state["wrapper"],guard,base.core.forbid,None)
                    try:
                        env=s.env
                        identity=base.core.inspect_reset(s)
                        assert identity["scene_sha256"]==card["expected_scene"]
                        assert identity["goal_xy"]==job["fullfield_goal_xy"]
                        np.testing.assert_allclose(identity["actual_execution_pose"],job["fullfield_start_pose"],rtol=0,atol=1e-12)
                        assert env.frame_skip==1 and env.model.opt.timestep==.002
                        assert env.data.time==env.step_count==s.steps==0
                        assert np.max(np.abs(env.data.qvel))<1e-10
                        packet=s.packet().copy()
                        integral=base.ref_integration(s).copy()
                        assert packet.shape==(120,) and np.isfinite(packet).all()
                        from reset_contract import check_history
                        check_history(*s.w.get(env),job["fullfield_start_pose"],s.goal)
                        obstacles=inventory.geometry(env,mujoco,role=="audit")
                        assert obstacles==expected and len(obstacles)==21
                        collisions=base.ref.contacts(env,mujoco)
                        bounds=body_bounds(env)
                        post=base.ref.MovingCylinder(env,card["motion"],mujoco)
                        rays,hits=base.ref.exposure(post)
                        base.equal(rays,packet[:48])
                        phases=base.window.phase_checks(post)
                        post.restore()
                        base.equal(integral,base.ref_integration(s))
                        base.equal(packet,s.packet())
                        assert base.core.inspect_reset(s)==identity
                        assert env.data.time==env.step_count==s.steps==0
                        assert bool(env._collision())==bool(collisions)
                        arrays=dict(packet=packet,integration=integral,rays=rays,hits=hits,
                                    qpos=env.data.qpos.copy(),qvel=env.data.qvel.copy())
                        np.savez(work/(key+".npz"),**arrays)
                        row=dict(identity=identity,obstacles=obstacles,contacts=collisions,body_bounds=bounds,
                                 motion=card["motion"],phase_probes=phases,physics=0,policy_calls=0,
                                 eligible=not collisions and bounds["inside"],
                                 array_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()})
                        checks[key]=row
                        write(work/(key+".json"),row)
                        print(key,"eligible",row["eligible"],"contacts",collisions,flush=True)
                    finally:
                        s.close()
            guard()
            if role=="audit":
                main=side.read(OUT/"main/RESULT.json")
                assert checks==main["checks"]
                for key in checks:
                    with np.load(OUT/"main"/(key+".npz")) as a,np.load(work/(key+".npz")) as b:
                        assert a.files==b.files
                        for field in a.files:
                            base.equal(a[field],b[field])
            assert len(checks)==auth["resets_per_role"]
            write(work/"RESULT.json",dict(state="ZERO_CHECKS_COMPLETE",checks=checks,resets=len(checks),
                  eligible=sum(r["eligible"] for r in checks.values()),physics=0,policy_calls=0,optimizer_updates=0))
    except BaseException:
        write(work/"ERROR.json",dict(error=traceback.format_exc(),completed=list(checks),physics=0))
        raise
    finally:
        write(work/"END.json",dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),
                                   elapsed=time.monotonic()-start,paused=paused,physics=0))


def finalize():
    auth=side.read(AUTH)
    leases.verify_inputs(auth)
    a,b=[side.read(OUT/r/"RESULT.json") for r in ("main","audit")]
    assert a==b and len(a["checks"])==8
    for role in ("main","audit"):
        start=side.read(OUT/role/"START.json")
        assert fixed.base.service.startticks(start["pid"])!=start["startticks"]
    files=sorted(p for p in OUT.rglob("*") if p.is_file())
    assert sum(p.stat().st_size for p in files)<auth["own_bytes"]
    members=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=fixed.sha(p)) for p in files]
    for row in members:
        assert fixed.sha(fixed.ROOT/row["path"])==row["sha256"]
    write(OUT/"LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS",members=members,remote="NOT_READ_BACK"))
    result=dict(state="NATIVE_ZERO_PASS" if a["eligible"]==8 else "GEOMETRY_INELIGIBLE_STOP",
                eligible=a["eligible"],denominator=8,resets=16,physics=0,policy_calls=0,optimizer_updates=0,
                audit="PASS",missing=0,remote="NOT_READ_BACK",authorization_sha256=fixed.sha(AUTH),
                local_readback_sha256=fixed.sha(OUT/"LOCAL_READBACK.json"))
    write(OUT/"CHECKED_RESULTS.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="register":register()
    elif mode in ("main","audit"):run(mode)
    elif mode=="finalize":finalize()
    else:raise ValueError(mode)

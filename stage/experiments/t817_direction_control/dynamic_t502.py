"""Frozen T786 on the registered moving-cylinder T502 panel."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

import global_static_report as report
import global_static_wide8_switch as leases

fixed = leases.fixed
ENTRY = Path(__file__).resolve()
ROSTER = fixed.DOC / "DYNAMIC_T502_ROSTER.json"
STATIC = fixed.DOC / "STATIC_RESULTS.json"
PROTOCOL = fixed.DOC / "OVERNIGHT_STATIC_TO_DYNAMIC.md"
PILOT = (fixed.RUNS / "memory_weighted_fork/safety_ppo_pinned_worker_recovery")
GEOMETRY = fixed.ROOT / "stage/experiments/t761_shared_native_transfer/t761_geometry.py"
TASKS_PER_BLOCK = 4
FILE_CAP = 8 * 2**20
COLUMNS = 10
read, write = fixed.read, fixed.base.write


def name_for(index):
    return f"dynamic_t502_t786_{index:02d}"


def configuration(name):
    index = int(name.rsplit("_", 1)[1])
    assert 0 <= index < 6 and name == name_for(index)
    roster, panel = read(ROSTER), read(fixed.ROSTER)
    by_id = {row["id"]: row for row in panel["tasks"] if row["original_global_reset"]}
    entries = sorted(roster["rows"], key=lambda row: (row["sector"], row["offset"]))
    assert len(entries) == len(by_id) == 24 and {r["id"] for r in entries} == set(by_id)
    assert sum(r["cap"] for r in entries) == roster["simulated_steps_per_model_max"] == 1460600
    assert roster["dt_s"] == .002 and roster["amplitude_m"] == .45 and roster["period_s"] == 12
    records = []
    for row in entries[index*TASKS_PER_BLOCK:(index+1)*TASKS_PER_BLOCK]:
        original = by_id[row["id"]]
        assert original["step_cap"] == row["cap"]
        job = dict(original["job"], initial_contract=fixed.reset_contract(original))
        assert job["initial_contract"]["scene_sha256"] == roster["scene"]
        records.append(dict(original, job=job, motion=row))
    return roster, panel, records


def plan(name):
    cfg = read(fixed.authorization(name))
    _, _, rows = configuration(name)
    assert cfg["row_ids"] == [r["id"] for r in rows]
    return cfg, rows, {int(k): v for k,v in cfg["assignment"].items()}


def register(name):
    index = int(name.rsplit("_",1)[1])
    assert not fixed.folder(name).exists()
    failed = fixed.RUNS/"dynamic_t502_t786_00"
    original = fixed.DOC/"DYNAMIC_T502_T786_00_AUTHORIZATION.json"
    snapshot = fixed.DOC/"DYNAMIC_T502_INITIAL_ENTRY.py"
    progress = read(failed/"PROGRESS.json")
    assert progress["state"] == "INCOMPLETE" and progress["native_attempts"] == progress["steps_recorded"] == 0
    assert not (failed/"GO.json").exists()
    assert read(failed/"LOCAL_READBACK.json")["state"] == "LOCAL_SHA256_READBACK_PASS"
    assert fixed.sha(snapshot) == read(original)["inputs"][str(ENTRY.relative_to(fixed.ROOT))]
    static = read(PILOT / "RESULT.json")
    assert static["state"] == "PASS" and (PILOT / "LOCAL_READBACK.json").is_file()
    assert static["result"]["verified"] and not static["result"]["gate"]["pass_gate"]
    if index:
        previous = fixed.folder(name_for(index-1))
        if index == 1:
            censored = read(previous/"CENSORED_AUDIT.json")
            assert censored["state"] == "CENSORED_TELEMETRY_READBACK"
            assert censored["native_attempts"]==4 and len(censored["rows"])==4
        else:
            assert read(previous / "AUDIT.json")["state"] == "AUDIT_PASS"
        assert read(previous / "LOCAL_READBACK.json")["state"] == "LOCAL_SHA256_READBACK_PASS"
    roster, panel, rows = configuration(name)
    pins = dict(panel["inputs_sha256"])
    pins.update(read(fixed.base.AUTH)["input_sha256"])
    pins.update(roster["source_sha256"])
    for p in (ROSTER, STATIC, PROTOCOL, ENTRY, GEOMETRY, leases.ENTRY, fixed.ENTRY,
              PILOT/"RESULT.json", PILOT/"LOCAL_READBACK.json", original, snapshot,
              failed/"PROGRESS.json", failed/"LOCAL_READBACK.json"):
        pins[str(p.relative_to(fixed.ROOT))] = fixed.sha(p)
    if index:
        prior_auth = fixed.authorization(name_for(0))
        retry_source = fixed.DOC/"DYNAMIC_T502_RECOVERY_ENTRY.py"
        assert fixed.sha(retry_source) == read(prior_auth)["inputs"][str(ENTRY.relative_to(fixed.ROOT))]
        for p in (retry_source,prior_auth,fixed.folder(name_for(0))/"CENSORED_AUDIT.json",
                  previous/"LOCAL_READBACK.json"):
            pins[str(p.relative_to(fixed.ROOT))] = fixed.sha(p)
    budget = sum(r["step_cap"] for r in rows)
    assert budget < 4 * 84000
    cfg = dict(name=name, unit=fixed.unit(name), model=panel["policy"], max_physics=budget,
               optimizer_updates=0, max_native=len(rows), max_reset_checks=len(rows),
               assignment={str(8+i): [i] for i in range(len(rows))},
               wall_seconds=720, max_cpu_pause_seconds=120, own_bytes=50*2**20,
               row_ids=[r["id"] for r in rows], inputs=pins)
    leases.verify_inputs(cfg)
    with fixed.authorization(name).open("x") as f:
        json.dump(cfg,f,indent=2)
        f.write("\n")


def motion_xy(motion, step):
    angle = math.tau * (int(step) * .002) / 12.
    return np.asarray(motion["origin_xy"]) + (.45 * math.sin(angle)) * np.asarray(motion["unit_motion_xy"])


class MovingCylinder:
    """Update just the registered world cylinder and its static BVH ancestors."""
    def __init__(self, env, row, mujoco):
        self.env, self.row, self.mj = env, row, mujoco
        model = env.model
        self.geom = model.geom(row["moving_geom"]).id
        self.origin = model.geom_pos[self.geom].copy()
        assert model.geom_bodyid[self.geom] == 0
        assert model.geom_type[self.geom] == mujoco.mjtGeom.mjGEOM_CYLINDER
        assert np.array_equal(self.origin[:2], row["origin_xy"])
        assert np.array_equal(model.geom_quat[self.geom], [1.,0.,0.,0.])
        assert model.geom_size[self.geom,0] == row["radius_m"]
        base = int(model.body_bvhadr[0])
        limit = base + int(model.body_bvhnum[0])
        parents = {}
        for node in range(base, limit):
            for child in model.bvh_child[node]:
                if child >= 0:
                    parents[base+int(child)] = node
        self.leaf, = (node for node in range(base, limit)
                      if model.bvh_nodeid[node] == self.geom and (model.bvh_child[node] == -1).all())
        self.ancestors = []
        node = self.leaf
        while node != base:
            node = parents[node]
            self.ancestors.append((node, *(base+int(c) for c in model.bvh_child[node])))
        self.nodes = [self.leaf, *(p[0] for p in self.ancestors)]
        self.original_boxes = model.bvh_aabb[self.nodes].copy()

    def place(self, step):
        model = self.env.model
        model.geom_pos[self.geom,:2] = motion_xy(self.row, step)
        aabb = model.bvh_aabb
        aabb[self.leaf,:3] = model.geom_pos[self.geom]
        for node,left,right in self.ancestors:
            a,b = aabb[left],aabb[right]
            lo = np.minimum(a[:3]-a[3:], b[:3]-b[3:])
            hi = np.maximum(a[:3]+a[3:], b[:3]+b[3:])
            aabb[node,:3] = .5*(lo+hi)
            aabb[node,3:] = np.nextafter(.5*(hi-lo), np.inf)

    def restore(self):
        model = self.env.model
        model.geom_pos[self.geom] = self.origin
        model.bvh_aabb[self.nodes] = self.original_boxes

    def check_readback(self, data, step):
        assert np.array_equal(data.geom_xpos[self.geom,:2], motion_xy(self.row, step))
        assert np.array_equal(data.geom_xpos[self.geom], self.env.model.bvh_aabb[self.leaf,:3])


def contacts(env, mujoco, data=None):
    data = env.data if data is None else data
    model = env.model
    names = set()
    for item in data.contact[:data.ncon]:
        first,second = int(item.geom1),int(item.geom2)
        robot_a = int(model.geom_bodyid[first]) in env.robot_body_ids
        robot_b = int(model.geom_bodyid[second]) in env.robot_body_ids
        if robot_a == robot_b or item.dist > .002:
            continue
        obstacle = second if robot_a else first
        name = model.geom(obstacle).name
        body = model.body(int(model.geom_bodyid[obstacle])).name
        if not any(token in (name+" "+body).lower() for token in ("floor","ground","plane")):
            names.add(name)
    return sorted(names)


def phase_checks(post):
    env, mj = post.env, post.mj
    model = env.model
    from t761_geometry import refit_world

    quiet = mj.MjData(model)
    contact_probe = mj.MjData(model)
    quiet.qpos[:] = contact_probe.qpos[:] = env.data.qpos
    radius = post.row["radius_m"]
    verified = []
    original_aabb = model.geom_aabb[post.geom].copy()
    original_rbound = model.geom_rbound[post.geom].item()
    original_tree = model.bvh_aabb.copy()
    try:
        for step in (1500, 4500):
            post.place(step)
            boxes = model.bvh_aabb[post.nodes].copy()
            refit_world(model,[post.geom])
            exact = model.bvh_aabb[post.nodes]
            # A fresh full refit recomputes even unchanged subtrees. The floor's
            # world box extends to 1e10 and can differ by several ULPs there.
            tolerance = 8*np.spacing(np.maximum(np.abs(boxes),np.abs(exact)))
            assert np.all(np.abs(boxes-exact) <= np.maximum(1e-12,tolerance))
            assert np.array_equal(boxes[0,:3],exact[0,:3])
            model.bvh_aabb[post.nodes] = boxes
            mj.mj_forward(model, quiet)
            post.check_readback(quiet, step)
            center = quiet.geom_xpos[post.geom].copy()
            ray_index = np.array([-1],dtype=np.int32)
            ray_start = center + [radius+.025,0.,0.]
            distance = mj.mj_ray(model,quiet,ray_start,np.array([-1.,0.,0.]),
                                 np.ones(6,dtype=np.uint8),1,-1,ray_index)
            assert ray_index[0] == post.geom and abs(distance-.025) < 1e-11
            contact_probe.qpos[:2] = center[:2]
            mj.mj_forward(model, contact_probe)
            assert post.row["moving_geom"] in contacts(env,mj,contact_probe)
            assert quiet.time == contact_probe.time == env.data.time == 0
            verified.append(dict(sample_step=step,cylinder=center.tolist(),ray_metres=distance,
                                 contact_probe=True))
    finally:
        post.restore()
        model.geom_aabb[post.geom] = original_aabb
        model.geom_rbound[post.geom] = original_rbound
        model.bvh_aabb[:] = original_tree
    return verified


def exposure(post):
    env, mj = post.env,post.mj
    x,y,yaw = env._pose()[:3]
    origin = np.array([x+.48*math.cos(yaw),y+.48*math.sin(yaw),.36])
    options = np.ones(6,dtype=np.uint8)
    index = np.array([-1],dtype=np.int32)
    hit = np.zeros(48, dtype=bool)
    ranges = np.ones(48,dtype=np.float32)
    angles = np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32)
    for i,az in enumerate(angles):
        theta = yaw+float(az)
        direction = np.array([math.cos(theta),math.sin(theta),0.])
        distance = mj.mj_ray(env.model,env.data,origin,direction,options,1,env.base_body_id,index)
        if 0 <= distance < 6.:
            ranges[i] = distance/6.
            hit[i] = index[0] == post.geom
    return ranges,hit


def worker(name, slot, cpu, end):
    cfg, rows, slots = plan(name)
    i, = slots[slot]
    run = fixed.folder(name)
    row, motion = rows[i], rows[i]["motion"]
    job = row["job"]
    guard_lease = leases.Lease(run/f"LEASE_{slot}.u8")
    with ExitStack() as stack:
        stack.callback(guard_lease.close)
        def guard(physical=False):
            guard_lease.check(run)
            if time.time() >= end:
                raise TimeoutError("Dynamic native deadline")
        guard()
        C,L,N,affinity = leases.bind(stack,cpu)
        import mujoco
        sys.path.insert(0, str(GEOMETRY.parent))
        C.DOC = C.OUT = run
        C.requests = lambda: [(r["id"], None) for r in rows]
        weights = fixed.load_frozen(C,L,cfg["model"])
        frozen_config = fixed.base.frozen_native_setup.install(None)
        N.start(cpu-8,end)
        stack.callback(N.close)
        native = N.worker
        native["module"].ACTIVE = dict(native["original"],circle_shift_x_m=job["circle_shift_x_m"])
        actor = native["actor"]
        L.set_adapters(actor,weights)
        actor.sample = False
        actor.rng = None
        assert actor.phash() == cfg["model"]
        def open_session(witness):
            result = native["owner"].Session(job,native["native"],native["create"],native["wrapper"],
                                              guard,witness,actor)
            actual = fixed.reset_values(result.packet(),result.initial,result.scene,result.goal)
            assert actual == job["initial_contract"] and result.env.frame_skip == 1
            assert result.env.model.opt.timestep == .002
            return result

        def never_step():
            raise AssertionError("preflight must have zero physics")
        check = open_session(never_step)
        try:
            x = check.packet().copy()
            integral = check.initial.copy()
            post = MovingCylinder(check.env,motion,mujoco)
            proofs = phase_checks(post)
            assert np.array_equal(check.packet(),x)
            assert np.array_equal(integral,native["owner"].E.N.K.R.integration(check.env))
            assert np.array_equal(exposure(post)[0],x[:48])
            before = check.env.data.geom_xpos.copy()
            post.place(0)
            quiet = mujoco.MjData(check.env.model)
            quiet.qpos[:] = check.env.data.qpos
            mujoco.mj_forward(check.env.model,quiet)
            post.check_readback(quiet,0)
            assert np.array_equal(before[post.geom],quiet.geom_xpos[post.geom])
            post.restore()
            assert check.steps == check.env.step_count == 0
        finally:
            check.close()
        write(run/f"READY_{slot}.json",dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),
              steps=0,resets={i:job["initial_contract"]},phase_checks=proofs,affinity=affinity,
              native_config=frozen_config))
        while not (run/"GO.json").exists():
            guard()
            time.sleep(.05)
        guard()
        write(run/f"ATTEMPT_{i:02d}.json",dict(id=row["id"],motion=motion,policy=cfg["model"]))
        ledger = stack.enter_context((run/f"STEPS_{i:02d}.u8").open("xb",buffering=0))
        physical = stack.enter_context((run/f"PHYSICS_{i:02d}.f64").open("xb"))
        def charge():
            ledger.write(b"\x01")
            env = session.env
            assert session.steps == env.step_count <= row["step_cap"]
            assert abs(env.data.time-session.steps*.002) < 1e-8
            post.check_readback(env.data,session.steps)
            pos = env.data.geom_xpos[post.geom,:2]
            robot = env._pose()[:3]
            flags = (session.info["collision"],session.info["reach_goal"],session.trunc)
            data = np.asarray([session.steps,env.data.time,*pos,*robot,*flags],dtype="<f8")
            physical.write(data.tobytes())

        session = open_session(charge)
        stack.callback(session.close)
        env = session.env
        post = MovingCylinder(env,motion,mujoco)
        original_step = native["native"].step_checked
        original_hash = native["owner"].E.N.K.C.model_hash
        hits = []
        def dynamic_step(live, command):
            assert live is env
            post.place(live.step_count+1)
            return original_step(live,command)

        def normalized_scene(live):
            assert live is env
            position = live.model.geom_pos[post.geom].copy()
            live.model.geom_pos[post.geom] = post.origin
            try:
                return original_hash(live)
            finally:
                live.model.geom_pos[post.geom] = position

        with patch.object(native["native"],"step_checked",dynamic_step), patch.object(
                native["owner"].E.N.K.C,"model_hash",normalized_scene),L.torch.no_grad():
            while not session.done():
                guard()
                ranges, rays = exposure(post)
                assert np.array_equal(session.packet()[:48],ranges)
                hits.append(rays)
                session.step()

        physical.flush()
        data = np.fromfile(physical.name,dtype="<f8").reshape(-1,COLUMNS)
        result = session.arrays()
        assert len(data) == session.steps == int(result["native_counts"].sum(dtype=np.int64))
        raw = run/f"episode_{i:02d}.npz"
        with raw.open("xb") as out:
            np.savez_compressed(out,states=result["states"],actions=result["actions"],
                counts=result["native_counts"],flags=result["end_flags"],goal=session.goal,
                scene=np.asarray(session.scene),initial=session.initial,
                final=result["final_native_integration"],hit_beams=np.asarray(hits),
                start_pose=np.asarray(job["fullfield_start_pose"]))
        names = contacts(env,mujoco)
        assert bool(names) == bool(result["end_flags"][-1,0])
        write(run/f"DONE_{i:02d}.json",dict(id=row["id"],steps=session.steps,
              contacts=names,sha256=fixed.sha(raw),physics_sha256=fixed.sha(Path(physical.name))))


def audit(name, cpu):
    cfg,rows,_ = plan(name)
    run = fixed.folder(name)
    previous = {r["id"]:r["T786"]["outcome"] for r in read(STATIC)["ordered_results"]
                if r["cohort"].startswith("fullfield_")}
    done = []
    lease = leases.Lease(run/"LEASE_audit.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        _,L,_,_ = leases.bind(stack,cpu)
        actor = L.make_actor()
        L.set_adapters(actor,L.torch.load(fixed.ROOT/"stage/runs/t786_ppo_retention_baseline/after_batch_4.pt",
                       map_location="cpu",weights_only=True)["adapters"])
        assert actor.phash() == cfg["model"]
        stack.enter_context(L.torch.no_grad())
        for i,row in enumerate(rows):
            lease.check(run)
            motion = row["motion"]
            proof = read(run/f"READY_{8+i}.json")
            assert proof["steps"] == 0 and proof["resets"][str(i)] == row["job"]["initial_contract"]
            assert len(proof["phase_checks"]) == 2
            for phase, sign in zip(proof["phase_checks"],(1,-1),strict=True):
                expected = np.asarray(motion["origin_xy"])+sign*.45*np.asarray(motion["unit_motion_xy"])
                assert np.allclose(phase["cylinder"][:2],expected,atol=1e-12,rtol=0)
                assert abs(phase["ray_metres"]-.025)<1e-11 and phase["contact_probe"]
            summary = read(run/f"DONE_{i:02d}.json")
            raw, physical = run/f"episode_{i:02d}.npz",run/f"PHYSICS_{i:02d}.f64"
            assert summary["id"] == row["id"] and fixed.sha(raw) == summary["sha256"]
            assert fixed.sha(physical) == summary["physics_sha256"]
            data = np.fromfile(physical,dtype="<f8").reshape(-1,COLUMNS)
            n = len(data)
            assert 0 < n == summary["steps"] <= row["step_cap"]
            assert (run/f"STEPS_{i:02d}.u8").read_bytes() == b"\x01"*n
            steps = np.arange(1,n+1)
            assert np.array_equal(data[:,0],steps)
            assert np.max(np.abs(data[:,1]-.002*steps)) < 1e-8
            offset = .45*np.sin(np.pi*(steps/3000.))
            positions = np.asarray(motion["origin_xy"])+offset[:,None]*np.asarray(motion["unit_motion_xy"])
            assert np.max(np.abs(data[:,2:4]-positions)) < 1e-12
            with np.load(raw,allow_pickle=False) as z:
                states, actions, counts, flags = (z[k] for k in ("states","actions","counts","flags"))
                assert fixed.reset_values(states[0],z["initial"],z["scene"].item(),z["goal"]) == proof["resets"][str(i)]
                assert len(states) == len(actions) == len(flags) == len(counts)
                assert states.shape[1:] == (120,) and actions.shape[1:] == (2,)
                assert np.array_equal(states[1:,117:119],actions[:-1])
                assert not states[0,117:119].any()
                assert counts[:-1].min(initial=100)==counts[:-1].max(initial=100)==100
                assert 1 <= counts[-1] <= 100 and int(counts.sum()) == n
                assert np.array_equal(flags[-1],data[-1,7:]) and flags[-1].sum()==1
                assert not flags[:-1].any() and not data[:-1,7:].any()
                actor.reset_noise()
                actor.sample = False
                actor.rng = None
                hidden = None
                for k,(packet,command) in enumerate(zip(states,actions,strict=True)):
                    if k%16 == 0:
                        lease.check(run)
                    proposal,_,hidden,_ = actor.step(L.torch.from_numpy(packet[None]),hidden)
                    assert np.array_equal(command,proposal[0].numpy())
                terminal = ("collision","arrival","timeout")[int(np.flatnonzero(flags[-1])[0])]
                remaining = float(np.linalg.norm(data[-1,4:6]-z["goal"]))
                assert terminal!="arrival" or remaining<=.2
                assert terminal!="timeout" or n==row["step_cap"]
                assert bool(summary["contacts"]) == (terminal=="collision")
                max_xy = float(np.abs(data[:,4:6]).max())
                outcome = "boundary" if max_xy > 7.5 else terminal
                beams = z["hit_beams"]
                assert beams.shape == (len(states),48) and beams.dtype == np.bool_
                at = np.r_[0, np.cumsum(counts,dtype=np.int64)[:-1]]
                pose = np.vstack((z["start_pose"],data[:,4:7]))[at]
                post_xy = np.vstack((motion["origin_xy"],data[:,2:4]))[at]
                ray_packets, ray_indices = np.nonzero(beams)
                assert np.all(states[ray_packets,ray_indices] < 1.)
                azimuth = np.linspace(-.75*np.pi,.75*np.pi,48,dtype=np.float32).astype(np.float64)
                yaw = pose[ray_packets,2]
                base_pos = pose[ray_packets,:2] + .48*np.column_stack((np.cos(yaw),np.sin(yaw)))
                toward = yaw+azimuth[ray_indices]
                ray_end = base_pos + (6.*states[ray_packets,ray_indices,None])*np.column_stack(
                    (np.cos(toward),np.sin(toward)))
                radii = np.linalg.norm(ray_end-post_xy[ray_packets],axis=1)
                np.testing.assert_allclose(radii,motion["radius_m"],atol=5e-6,rtol=0)
                hit_count = int(np.count_nonzero(beams.any(axis=1)))
            range_surface = np.linalg.norm(data[:,2:4]-data[:,4:6],axis=1)-motion["radius_m"]
            done.append(dict(id=row["id"],distance_m=row["distance_m"],static=previous[row["id"]],
                 outcome=outcome,native_terminal=terminal,steps=n,remaining_m=remaining,
                 moving_contact=motion["moving_geom"] in summary["contacts"],contacts=summary["contacts"],
                 min_base_to_moving_surface_m=float(range_surface.min()),policy_packets_with_hit=hit_count,
                 sha256=summary["sha256"],physics_sha256=summary["physics_sha256"]))
    physical_steps = sum(x["steps"] for x in done)
    assert physical_steps <= cfg["max_physics"]
    write(run/"AUDIT.json",dict(state="AUDIT_PASS",policy=cfg["model"],rows=done,
          physics=physical_steps,independent_audit_physics=0,optimizer_updates=0))


def main():
    mode,name,*args = sys.argv[1:]
    canonical_authorization, canonical_unit = fixed.authorization, fixed.unit
    def recovery_name(block):
        return block+"_recovery" if block==name_for(0) else block
    fixed.folder = lambda block: fixed.RUNS / recovery_name(block)
    fixed.authorization = lambda block: canonical_authorization(recovery_name(block))
    fixed.unit = lambda block: canonical_unit(recovery_name(block))
    fixed.FILE_BYTES = FILE_CAP
    fixed.load_plan = plan
    fixed.consumed_attempts = lambda: {
        row["id"] for i,row in enumerate(configuration(name)[2])
        if (fixed.folder(name)/f"ATTEMPT_{i:02d}.json").exists()
    }
    signal.signal(signal.SIGTERM,fixed.stop)
    if mode == "register":
        register(name)
    elif mode == "supervise":
        leases.ENTRY = ENTRY
        sys.exit(leases.supervise(name))
    elif mode == "worker":
        worker(name,int(args[0]),int(args[1]),float(args[2]))
    elif mode == "audit":
        audit(name,int(args[0]))
    elif mode == "closeout":
        report.closeout(name)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()

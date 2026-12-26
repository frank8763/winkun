"""Four registered frozen-T786 continuations from two exact eight-hold prefixes."""

import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_south_prefix_native as native
from memory_weighted_early_handoff_020 import describe
from memory_weighted_south_interior_right_arc import tilt_pad


pair, cycle, core = native.pair, native.cycle, native.core
extended = native.extended
DOC = cycle.DOC / "north_south_stochastic_suffix_8hold"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
UNIT = "stage-stochastic-suffix-8hold"
SEEDS = {"main": [2026121002, 2026121003], "audit": [2026121004, 2026121005]}
FORK, HOLD, CAP = 8, 100, 34697
SIGMA = np.array([.05, .05])
RECORDS = ("vehicle_geometry_topology", "vehicle_articulated_bounds")
TAPE_FIELDS = ("innovations", "raw_actions", "atom", "locations", "logp", "stochastic")
HISTORY = ("history_poses", "history_goals", "history_times")


def register():
    cycle.quiet()
    assert os.sched_getaffinity(0) == {14}
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    auth, sources = native.config_and_sources()
    for doc, run in ((native.ZERO_DOC, native.ZERO_RUN), (native.END_DOC, native.END_RUN)):
        sources.update(native.pin_parent(doc, run))
    proof = cycle.read(native.END_RUN / "main_result.json")
    assert proof["same_prefix_verified_families"] == 2 and proof["same_prefix_eligible_pairs"] == 0
    prior = cycle.read(native.END_DOC / "AUTHORIZATION.json")["inputs_sha256"]
    for name, digest in prior.items():
        assert not any(item in name for item in cycle.FORBIDDEN), name
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == digest, name
        sources.add(path)

    for role, key in pair.KEYS.items():
        root, _, _, _, _ = pair.sources(auth, key, False)
        assert root["cap"] == CAP and root["hold_physics_steps"] == HOLD
        path = native.END_RUN / role / "FORK_STATE.npz"
        sources.update((path, *cycle.verified_index(native.END_DOC, [path])))
    for name in RECORDS:
        paths = [cycle.RUN / name / f"{role}_result.json" for role in SEEDS]
        sources.update((*paths, *cycle.verified_index(cycle.DOC / name, paths)))

    sources.update((ENTRY, DOC/"PROTOCOL.md", pair.volume.ENTRY, cycle.READBACK))
    for module in tuple(sys.modules.values()):
        location = getattr(module, "__file__", None)
        if location and location.endswith(".py"):
            path = Path(location).resolve()
            if path.is_relative_to(cycle.ROOT):
                sources.add(path)
    paths = sorted(str(path.relative_to(cycle.ROOT)) for path in sources)
    assert not any(word in path for path in paths for word in cycle.FORBIDDEN)
    hashes = {path: cycle.file_sha(cycle.ROOT / path) for path in paths}
    now = time.time()
    auth.update(state="REGISTERED", unit=UNIT+".service", seeds=SEEDS, raw_sigma=SIGMA.tolist(),
                role_cpus={"main": 14, "audit": 15}, fork_decision=FORK, start_epoch=now,
                stop_epoch=now+520, scout_wait_stop_epoch=now+120, role_limit_s=370,
                run_bytes_max=32*2**20, max_file_bytes=8*2**20, max_initializations_per_role=2,
                max_native=4, max_physics=4*CAP, max_sampling_calls=4*((CAP+HOLD-1)//HOLD-FORK),
                max_optimizer_steps=0, max_acceptance=0, transport_admission_limit_s=40,
                transport_limit_s=150, inputs_sha256=hashes)
    cycle.write(DOC/"AUTHORIZATION.json", auth)
    cycle.service.launch(UNIT, "14-15", 525, (ENTRY, "supervise"), DOC/"LAUNCH.json")


def save_arrays(path, file):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **file)


def collect(auth, role, seed, actor, torch, root, reset, source, reference, session, worker, folder, guard):
    assert core.inspect_reset(session) == reset
    height = cycle.read(cycle.ROOT / auth["height_domain"][role])
    home = np.asarray(height["reference_joint_positions"])
    domain, bounds = height["domain"], native.field(root)
    field = bounds["lower"], bounds["upper"]
    env = session.env
    assert not env._collision() and session.cap == CAP and env.model.opt.timestep == .002 and env.frame_skip == 1
    cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert cols == extended.POSTURE[7:] and not extended.domain_violations(env.data.qpos, cols, home, domain, role == "audit")
    integration = worker["owner"].E.N.K.R.integration
    actor.reset_noise()
    actor.sample = False
    actor.rng = np.random.default_rng(seed)
    hidden = None
    packets, actions, starts = [], [], []
    last = None
    base_charge = session.physics

    with (folder/"physics.f64").open("xb") as stream:
        def charge():
            nonlocal last
            base_charge()
            assert session.steps == env.step_count <= CAP
            row = np.array([session.steps, env.data.time, *env.data.qpos[extended.POSTURE],
                            bool(session.info.get("collision")), bool(session.info.get("reach_goal")),
                            bool(session.trunc), env._collision()], dtype="<f8")
            stream.write(row.tobytes())
            last = extended.check_row(row, home, domain, field, role == "audit")
            if extended.inadmissible(last):
                raise extended.AdministrativeStop("First invalid physical step")

        session.physics = charge
        try:
            with torch.no_grad():
                while not session.done():
                    guard()
                    k = len(packets)
                    packet = session.packet().copy()
                    if k <= FORK:
                        assert session.steps == k*HOLD and core.same(packet, source["states"][k])
                    if k == FORK:
                        assert not env._collision()
                        assert core.same(np.asarray(session.digests), source["hold_hash"][:FORK])
                        assert not any(item["stochastic"] for item in actor.tape)
                        integral = integration(env).copy()
                        history = session.w.get(env)
                        assert core.same(integral, reference["integration"])
                        assert all(core.same(value, reference[name]) for name, value in zip(HISTORY, history, strict=True))
                        assert core.same(packet, reference["packet"]) and core.same(session.previous, reference["previous"])
                        assert abs(env.data.time-1.6) < 1e-8
                    actor.sample = k >= FORK
                    proposal, _, hidden, _ = actor.step(torch.from_numpy(packet[None]), hidden)
                    action = source["actions"][k].copy() if k < FORK else proposal[0].numpy().copy()
                    if k == FORK:
                        hidden_array = hidden.numpy().copy()
                        assert core.same(hidden_array, reference["hidden"])
                        save_arrays(folder/"FORK_STATE.npz", dict(integration=integral, packet=packet,
                            hidden=hidden_array, previous=session.previous.copy(), clock_s=np.asarray(env.data.time),
                            **dict(zip(HISTORY, history, strict=True))))
                    packets.append(packet)
                    actions.append(action)
                    starts.append(session.steps)
                    session.step(forced=action)
                    if k < FORK:
                        assert core.same(session.digests[-1], source["hold_hash"][k]) and not session.done()
                    stream.flush()
            arrays = session.arrays(actor_fields=False)
            save_arrays(folder/"complete_episode.npz", dict(arrays, scene=np.asarray(session.scene),
                                                            goal=session.goal.copy()))
        except extended.AdministrativeStop:
            assert last is not None and extended.inadmissible(last)
        finally:
            session.physics = base_charge
            tape = {name: np.asarray([item[name] for item in actor.tape]) for name in TAPE_FIELDS}
            if len(tape["locations"]):
                loc, raw = tape["locations"], tape["raw_actions"]
                tape["latent_logp"] = (-.5*((raw-loc)/SIGMA)**2-np.log(SIGMA*np.sqrt(2*np.pi))).sum(axis=-1)
            save_arrays(folder/"commands.npz", dict(packets=np.asarray(packets), commands=np.asarray(actions),
                        start_steps=np.asarray(starts), completed_hold_hashes=np.asarray(session.digests), **tape))
    assert last is not None and session.steps > FORK*HOLD
    cycle.write(folder/"ACCOUNT.json", dict(physics=session.steps, attempted_holds=len(packets),
                completed_holds=len(session.rows), last_step=last))


def north_wall(auth, audit_role, data):
    body, topology = (cycle.read(cycle.RUN/name/f"{audit_role}_result.json") for name in reversed(RECORDS))
    height = cycle.read(cycle.ROOT/auth["height_domain"][audit_role])
    atlas = cycle.read(cycle.ROOT/auth["geometry"][audit_role])
    assert height["identity"] == body["identity"] == topology["identity"] == atlas["identity"]
    shapes = {item["id"]: item for item in topology["geometries"]}
    joints = {item["id"]: item for item in topology["joints"]}
    assert len(body["rows"]) == len(shapes) == 26
    rows = body["rows"]
    pad = np.array([tilt_pad(shapes[row["id"]], joints, height["domain"]["tilt_deg_max"], audit_role=="audit")
                    for row in rows])[:,None]
    low = np.array([row["lower_m"] for row in rows])-pad
    high = np.array([row["upper_m"] for row in rows])+pad
    wall = atlas["obstacles"]["real_rect_obs_0"]
    assert wall["position"][:2] == [0., 3.25] and wall["quaternion"] == [1., 0., 0., 0.]
    w, x, y, z = data[:,5:9].T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    cos, sin = np.cos(yaw)[:,None], np.sin(yaw)[:,None]
    lo_x = data[:,2:3]+np.minimum(cos*low[:,0],cos*high[:,0])+np.minimum(-sin*low[:,1],-sin*high[:,1])
    hi_x = data[:,2:3]+np.maximum(cos*low[:,0],cos*high[:,0])+np.maximum(-sin*low[:,1],-sin*high[:,1])
    lo_y = data[:,3:4]+np.minimum(sin*low[:,0],sin*high[:,0])+np.minimum(cos*low[:,1],cos*high[:,1])
    face, tip = wall["size"][0], wall["position"][1]+wall["size"][1]
    overlap = (lo_x <= face) & (hi_x >= -face)
    cleared = np.flatnonzero((hi_x < -face).all(axis=1))
    return dict(full_body_beyond_wall_step=int(data[cleared[0],0]) if len(cleared) else None,
                north_tip_clearance_lower_m=round(float(lo_y[overlap].min()-tip-1e-6),7) if overlap.any() else None)


def verify(auth, audit_role, owner, seed, actor, torch, guard):
    key = pair.KEYS[owner]
    folder = RUN/owner/str(seed)
    root, reset, archives, _, _ = pair.sources(auth, key, audit_role=="audit")
    donor = pair.DONORS[key]
    source = archives[donor]
    ref = pair.load_npz(native.END_RUN/owner/"FORK_STATE.npz")
    account = cycle.read(folder/"ACCOUNT.json")
    attempt = cycle.read(folder/"ATTEMPT.json")
    assert attempt == dict(seed=seed, key=key, policy=auth["policies"][1], reset=reset)
    trace = pair.load_npz(folder/"commands.npz")
    snap = pair.load_npz(folder/"FORK_STATE.npz")
    assert all(core.same(snap[name], ref[name]) for name in snap)
    assert native.archive_hold_digest(source, FORK-1, snap["integration"]) == source["hold_hash"][FORK-1].tobytes().hex()
    packets, actions, starts = (trace[name] for name in ("packets","commands","start_steps"))
    assert packets.shape == (len(actions),120) and actions.shape[1:] == (2,)
    assert len(actions) == account["attempted_holds"] and len(actions) > FORK
    assert core.same(packets[:FORK+1], source["states"][:FORK+1])
    assert core.same(actions[:FORK], source["actions"][:FORK])
    assert core.same(packets[1:,117:119], actions[:-1])
    assert core.same(trace["completed_hold_hashes"][:FORK], source["hold_hash"][:FORK])
    assert len(trace["completed_hold_hashes"]) == account["completed_holds"]
    np.testing.assert_array_equal(starts, np.arange(len(actions))*HOLD)
    np.testing.assert_array_equal(trace["stochastic"], np.arange(len(actions))>=FORK)
    assert not trace["innovations"][:FORK].any()
    np.testing.assert_array_equal(trace["innovations"][FORK:], np.random.default_rng(seed).normal(size=(len(actions)-FORK,2)))

    actor.reset_noise()
    actor.rng = np.random.default_rng(seed)
    hidden = None
    with torch.no_grad():
        for index, packet in enumerate(packets):
            guard()
            actor.sample = index >= FORK
            proposed, _, hidden, _ = actor.step(torch.from_numpy(packet[None]), hidden)
            if actor.sample:
                assert core.same(proposed[0].numpy(), actions[index])
            if index == FORK:
                assert core.same(hidden.numpy(), snap["hidden"])
    for name in TAPE_FIELDS:
        assert core.same(np.asarray([item[name] for item in actor.tape]), trace[name]), name
    loc, raw = trace["locations"][FORK:], trace["raw_actions"][FORK:]
    assert np.isfinite(raw).all() and np.isfinite(trace["logp"]).all()
    np.testing.assert_array_equal(raw, loc+SIGMA*trace["innovations"][FORK:])
    np.testing.assert_array_equal(raw.clip(-1,1).astype(np.float32), actions[FORK:])
    manual = np.array([sum(-.5*((u-m)/s)**2-math.log(s*math.sqrt(2*math.pi))
                           for u,m,s in zip(draw,mu,SIGMA,strict=True)) for draw,mu in zip(raw,loc,strict=True)])
    np.testing.assert_allclose(manual, trace["latent_logp"][FORK:], rtol=0., atol=1e-12)

    path = folder/"physics.f64"
    data = np.fromfile(path,dtype="<f8").reshape(-1,extended.ROW_SIZE)
    assert len(data) == account["physics"] <= CAP and 1 <= len(data)-int(starts[-1]) <= HOLD
    np.testing.assert_array_equal(data[:,0], np.arange(1,len(data)+1))
    np.testing.assert_allclose(data[:,1], data[:,0]*.002, rtol=0., atol=1e-8)
    assert not data[:-1,16:].any()
    height = cycle.read(cycle.ROOT/auth["height_domain"][audit_role])
    space = native.field(root)
    home = np.asarray(height["reference_joint_positions"])
    for index,row in enumerate(data):
        if index % 128 == 0:
            guard()
        event = extended.check_row(row,home,height["domain"],(space["lower"],space["upper"]),audit_role=="audit")
        if index < len(data)-1:
            assert not extended.inadmissible(event)
    assert event == account["last_step"]
    path_episode = folder/"complete_episode.npz"
    assert path_episode.exists() != extended.inadmissible(event)
    if path_episode.exists():
        episode = pair.load_npz(path_episode)
        assert core.same(episode["states"], packets) and core.same(episode["actions"], actions)
        assert core.same(episode["initial_native_integration"], source["initial_native_integration"])
        assert episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == reset["goal_xy"]
        np.testing.assert_array_equal(episode["native_counts"].cumsum()[:-1], starts[1:])
        assert np.isfinite(episode["rewards"]).all() and int(episode["native_counts"].sum()) == len(data)
        flags = [event["raw_collision"],event["raw_arrival"],event["raw_timeout"]]
        assert sum(flags) == 1 and not episode["end_flags"][:-1].any() and episode["end_flags"][-1].tolist()==flags
        outcome = ("collision","arrival","timeout")[flags.index(True)]
    elif event["boundary_sides"]:
        outcome = "boundary"
    elif event["domain"] and event["domain"] != ["missing"]:
        outcome = "posture_domain_exit"
    else:
        outcome = "missing"
    valid = data[:-1] if extended.inadmissible(event) else data
    progress = describe(valid,root["goal"],key)
    if key == "north":
        progress.update(north_wall(auth,audit_role,valid))
    return dict(key=key,seed=seed,outcome=outcome,physics=len(data),sampled_holds=len(raw),
                drive_saturated=int((np.abs(actions[FORK:,0])==1).sum()),
                first_sampled_command=actions[FORK].tolist(), progress=progress, last_step=event,
                fork_sha256=cycle.file_sha(folder/"FORK_STATE.npz"), telemetry_sha256=cycle.file_sha(path))


def solve(auth, role):
    assert auth["seeds"] == SEEDS and auth["raw_sigma"] == SIGMA.tolist() and auth["fork_decision"] == FORK
    role_dir = RUN/role
    role_dir.mkdir()
    key = pair.KEYS[role]
    root, reset, records, _, _ = pair.sources(auth,key,role=="audit")
    reference = pair.load_npz(native.END_RUN/role/"FORK_STATE.npz")
    deadline = cycle.read(RUN/"PROGRESS.json")["roles_deadline_epoch"]
    progress = cycle.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = cycle.runner.front.make_guard(deadline-8)
    logic, _, session_type, worker = native.setup(role_dir,deadline)
    keep, actor, backbone = core.load_models(logic,auth)
    assert actor.p["raw_sigma"] == SIGMA.tolist()
    try:
        for seed in auth["seeds"][role]:
            guard()
            folder = role_dir/str(seed)
            folder.mkdir()
            cycle.write(folder/"ATTEMPT.json", dict(seed=seed,key=key,policy=auth["policies"][1],reset=reset))
            session = native.open_root(key,root,session_type,worker,guard,lambda:None,role=="audit",folder)
            try:
                collect(auth,role,seed,actor,logic.L.torch,root,reset,records[pair.DONORS[key]],reference,
                        session,worker,folder,guard)
            except BaseException as error:
                cycle.write(folder/"PARTIAL.json", dict(physics=session.steps, error=repr(error),
                            completed_holds=len(session.rows)))
                raise
            finally:
                session.close()
    finally:
        assert logic.Native.close()==os.getpid()
    guard = cycle.worker_guard(RUN,auth,role)
    rows=[]
    for owner, seeds in auth["seeds"].items():
        for seed in seeds:
            while not (RUN/owner/str(seed)/"ACCOUNT.json").is_file():
                guard()
                time.sleep(.2)
            rows.append(verify(auth,role,owner,seed,actor,logic.L.torch,guard))
    assert [keep.phash(),actor.phash()] == auth["policies"]
    total = sum(row["physics"] for row in rows)
    draws = sum(row["sampled_holds"] for row in rows)
    assert len(rows)==auth["max_native"]==4 and total<=auth["max_physics"] and draws<=auth["max_sampling_calls"]
    return dict(state="STAGE_STOCHASTIC_SUFFIX_8HOLD_AUDITED", arms=rows, native_initializations=4,
                native_attempts=4, native_physics_steps=total, sampling_calls=draws, optimizer_steps=0,
                eight_hold_qualification_pairs_added=0, backbone_sha256=backbone)


def findings(result,status):
    title = "# 八持有后冻结 T786 的四次随机续行\n\n"
    if result is None:
        accounts={}
        for role,seeds in SEEDS.items():
            for seed in seeds:
                folder=RUN/role/str(seed)
                if (folder/"physics.f64").exists():
                    accounts[str(seed)]=(folder/"physics.f64").stat().st_size//(8*extended.ROW_SIZE)
        status.update(qualification_state="INCOMPLETE", available_physics_rows=accounts)
        return title+"四流独审未完成。已执行步数、日志和可用原件保留。 [执行](EXECUTION.json)\n"
    arms=result["arms"]
    labels=dict(arrival="安全到达",collision="碰撞",timeout="超时",boundary="场界截停",
                posture_domain_exit="姿态超域",missing="缺测")
    names=dict(north="北墙",south="南内带")
    status.update(qualification_state="STOCHASTIC_DIAGNOSTIC_COMPLETE", native_attempts=len(arms),
                  safety_arrivals=sum(row["outcome"]=="arrival" for row in arms), optimizer_steps=0)
    lines=["| 家族 | 种子 | 终局 | 物理步 | 最近目标距 | 满量程驱动持有 |",
           "|---|---:|---|---:|---:|---:|"]
    for row in arms:
        distance=row["progress"]["closest"]["distance_m"]
        lines.append(f"| {names[row['key']]} | {row['seed']} | {labels[row['outcome']]} | {row['physics']:,} | "
                     f"{distance:.8f} 米 | {row['drive_saturated']}/{row['sampled_holds']} |")
    lines += ["",f"合计 {result['native_physics_steps']:,} 物理步，{status['safety_arrivals']}/4 安全到达。"
              "两角色独审核全部实际命令及终局，优化器更新为零。随机结果单列，冻结确定性资格新增零。 [执行](EXECUTION.json)"]
    return title+"\n".join(lines)+"\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    engine=native.south.endpoints.pair
    with patch.object(cycle,"READBACK",pair.volume.ENTRY), patch.multiple(engine,DOC=DOC,RUN=RUN):
        if mode=="register":
            register()
        elif mode=="close":
            cycle.close(DOC,RUN,ENTRY,findings)
        elif mode=="recover_backup":
            cycle.archive(DOC,RUN,ENTRY,recovery=True)
        else:
            cycle.run_worker(DOC,RUN,ENTRY,mode,solve,supervise=engine.supervise)

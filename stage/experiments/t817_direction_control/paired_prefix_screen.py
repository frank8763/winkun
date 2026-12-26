"""Four predeclared training prefixes, one four-rollout block per prefix."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

import global_static_wide8_switch as leases
import global_static_report as report
import memory_weighted_stochastic_suffix_8hold as history

fixed = leases.fixed
native, core = history.native, history.core
domain = history.extended
DESIGN = fixed.DOC / "PAIRED_PREFIX_SCREEN_DESIGN.json"
PROTOCOL = DESIGN.with_suffix(".md")
ENTRY = Path(__file__).resolve()
OLD = history.DOC / "AUTHORIZATION.json"
CAP = 34697
HOLD = 100
FILE_BYTES = 8 * 2**20
NAMES = tuple(f"paired_prefix_screen_{key}_{k}" for key in ("north", "south") for k in (400, 800))
read, write = fixed.read, fixed.base.write


def jobs(name):
    ix = NAMES.index(name)
    design = read(DESIGN)
    p = design["prefixes"][ix]
    assert name.endswith(f"_{p['family']}_{p['step']}") and design["per_attempt_physics_max"] == CAP
    return p, [(seed, direction) for seed in design["streams"]["screen"][p["family"]]
               for direction in ("minus", "plus")]


def register(name):
    prefix, assignments = jobs(name)
    position = NAMES.index(name)
    if position:
        prev = fixed.folder(NAMES[position - 1])
        assert read(prev / "AUDIT.json")["state"] == "AUDIT_PASS"
        assert read(prev / "LOCAL_READBACK.json")["state"] == "LOCAL_SHA256_READBACK_PASS"
    assert not fixed.folder(name).exists()
    inputs = dict(read(OLD)["inputs_sha256"])
    inputs.update(read(DESIGN)["inputs_sha256"])
    for path in (DESIGN, PROTOCOL, ENTRY, Path(leases.__file__), fixed.ENTRY, history.ENTRY, Path(report.__file__),
                 Path(fixed.base.affinity.__file__), Path(fixed.base.resources.resource_isolation.__file__)):
        inputs[str(path.relative_to(fixed.ROOT))] = fixed.sha(path)
    ids = [f"{name}_{seed}_{sign}" for seed, sign in assignments]
    cfg = dict(name=name, unit=fixed.unit(name), prefix=prefix, inputs=inputs, row_ids=ids,
               assignment={str(8+i):[i] for i in range(4)}, wall_seconds=450,
               max_cpu_pause_seconds=120, max_native=4, max_reset_checks=4, max_physics=4*CAP,
               own_bytes=48*2**20, single_file_max=FILE_BYTES, optimizer_updates=0)
    leases.verify_inputs(cfg)
    with fixed.authorization(name).open("x") as stream:
        json.dump(cfg, stream, indent=2)
        stream.write("\n")


def plan(name):
    cfg = read(fixed.authorization(name))
    return cfg, [dict(id=row, original_global_reset=None, job={}) for row in cfg["row_ids"]], {
        int(slot): indices for slot, indices in cfg["assignment"].items()}


def source(p):
    cfg = read(OLD)
    key = p["family"]
    role = "main" if key == "north" else "audit"
    root, reset, refs, _, _ = native.pair.sources(cfg, key)
    src = refs[native.pair.DONORS[key]]
    height = read(fixed.ROOT / cfg["height_domain"][role])
    field = native.field(root)
    return root, reset, src, np.asarray(height["reference_joint_positions"]), height["domain"], (
        field["lower"], field["upper"])


def model(L):
    design = read(DESIGN)
    saved = L.torch.load(fixed.ROOT / design["checkpoint"], map_location="cpu", weights_only=True)
    actor = L.make_actor()
    L.set_adapters(actor, saved["adapters"])
    assert actor.phash() == design["policy"] and actor.p["raw_sigma"] == [.05,.05]
    return actor.eval().requires_grad_(False)


def reset_actor(actor, seed):
    actor.reset_noise()
    actor.sample = False
    actor.rng = np.random.default_rng(seed)


def decision(actor, torch, packet, carry):
    y, _, carry, _ = actor.step(torch.from_numpy(packet[None]), carry)
    return y[0].numpy().copy(), carry


def expected_branch(actor, torch, src, p, seed):
    reset_actor(actor, seed)
    carry = None
    for packet in src["states"][:p["step"]//HOLD+1]:
        command, carry = decision(actor, torch, packet, carry)
    assert command.tobytes().hex() == p["nominal"]
    for sign, delta in (("minus",-.03),("plus",.03)):
        applied = command.copy()
        applied[1] = float(command[1])+delta
        assert applied.tobytes().hex() == p[sign]
    return carry.numpy().copy()


def worker(name, slot, cpu, end):
    p, assignments = jobs(name)
    i = slot - 8
    seed, sign = assignments[i]
    root, reset, src, home, limits, field = source(p)
    run = fixed.folder(name)
    folder = run / f"arm_{i}"
    folder.mkdir()
    lease = leases.Lease(run / f"LEASE_{slot}.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        def guard(physical=False):
            lease.check(run)
            if time.time() >= end:
                raise TimeoutError("Stage native deadline")
        guard()
        C, L, N, proof = leases.bind(stack, cpu)
        from t665_native import Base
        actor = model(L)
        stack.enter_context(L.torch.no_grad())
        fork_hidden = expected_branch(actor,L.torch,src,p,seed)
        shadow = model(L)
        expected_branch(shadow,L.torch,src,p,seed)
        C.OUT, C.DOC = folder, run
        fixed.base.frozen_native_setup.install(None)
        N.start(cpu-8,end)
        stack.callback(N.close)
        state = N.worker
        def open_session(label, charge):
            evidence = folder / label
            evidence.mkdir()
            return native.open_root(p["family"],root,Base.F.FieldSession,state,guard,charge,False,evidence)
        zero = open_session("reset",core.forbid)
        try:
            assert core.inspect_reset(zero)==reset and not zero.env._collision()
            assert zero.cap == CAP and zero.env.frame_skip == 1 and zero.env.model.opt.timestep == .002
        finally:
            zero.close()
        write(run / f"READY_{slot}.json", dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),
              steps=0,resets={i:reset},affinity=proof,expected_branch_hidden=core.sha(fork_hidden.tobytes())))
        while not (run/"GO.json").exists():
            guard()
            time.sleep(.05)
        write(run/f"ATTEMPT_{i:02d}.json",dict(seed=seed,sign=sign,prefix=p,cap=CAP))
        flags = None
        with (run/f"STEPS_{i:02d}.u8").open("xb",buffering=0) as ledger, (folder/"physical.f64").open("xb") as physical:
            def charge():
                nonlocal flags
                ledger.write(b"\x01")
                e = session.env
                assert 0 < session.steps == e.step_count <= CAP
                row = np.array([session.steps,e.data.time,*e.data.qpos[domain.POSTURE],
                               bool(session.info.get("collision")),bool(session.info.get("reach_goal")),
                               bool(session.trunc),e._collision()],dtype="<f8")
                physical.write(row.tobytes())
                flags = domain.check_row(row,home,limits,field,False)
                if domain.inadmissible(flags):
                    raise domain.AdministrativeStop("outside qualified domain")
            session = open_session("native",charge)
            try:
                assert core.inspect_reset(session)==reset
                reset_actor(actor,seed)
                packets, commands, carries = [], [], []
                carry = None
                forced = np.frombuffer(bytes.fromhex(p[sign]),dtype="<f4").copy()
                cut = p["step"]//HOLD
                try:
                    while not session.done():
                        guard()
                        k = len(packets)
                        packet = session.packet().copy()
                        assert session.steps == k*HOLD
                        if k <= cut:
                            assert core.same(packet,src["states"][k])
                        actor.sample = k > cut
                        command, carry = decision(actor,L.torch,packet,carry)
                        if k < cut:
                            command = src["actions"][k].copy()
                        if k == cut:
                            integral = state["owner"].E.N.K.R.integration(session.env).copy()
                            assert native.archive_hold_digest(src,k-1,integral) == p["last_prefix_hold"]
                            assert core.same(np.asarray(session.digests),src["hold_hash"][:k])
                            assert core.sha(packet.tobytes()) == p["packet_sha256"]
                            assert session.previous.tobytes().hex() == p["previous_action"]
                            assert command.tobytes().hex()==p["nominal"] and core.same(carry.numpy(),fork_hidden)
                            assert all(core.same(v,src[n][k]) for v,n in zip(session.w.get(session.env),history.HISTORY,strict=True))
                            history.save_arrays(folder/"branch.npz",dict(integration=integral,packet=packet,carry=carry.numpy(),nominal=command,command=forced))
                            command=forced
                        if k == cut+1:
                            assert session.steps==p["release_step"] and session.pn == HOLD
                            assert core.same(session.previous,forced) and core.same(packet[117:119],forced)
                            assert np.isfinite(carry.numpy()).all() and packet[-1] == 1.
                            shadow.sample = True
                            shadow_command, shadow_carry = decision(shadow,L.torch,packet,L.torch.from_numpy(fork_hidden.copy()))
                            assert core.same(shadow_command,command) and core.same(shadow_carry.numpy(),carry.numpy())
                            z=np.random.default_rng(seed).normal(size=2)
                            tape=actor.tape[-1]
                            assert core.same(tape["innovations"],z)
                            assert core.same((tape["locations"]+.05*z).clip(-1,1).astype("<f4"),command)
                            history.save_arrays(folder/"release.npz",dict(packet=packet,previous=forced,carry=carry.numpy(),command=command,innovation=z))
                        packets.append(packet)
                        commands.append(command.copy())
                        carries.append(carry.numpy().copy())
                        session.step(forced=command)
                except domain.AdministrativeStop:
                    assert flags and domain.inadmissible(flags)
                assert flags and session.steps>0
                history.save_arrays(folder/"trace.npz", dict(packets=np.asarray(packets),commands=np.asarray(commands),
                    carries=np.asarray(carries),innovations=np.asarray([row["innovations"] for row in actor.tape]),
                    digests=np.asarray(session.digests)))
                if not domain.inadmissible(flags):
                    history.save_arrays(folder/"episode.npz",session.arrays(actor_fields=False))
                write(run/f"DONE_{i:02d}.json",dict(seed=seed,sign=sign,steps=session.steps,last=flags))
            finally:
                session.close()


def audit(name, cpu):
    p, assignments = jobs(name)
    run = fixed.folder(name)
    root,reset,src,home,limits,field=source(p)
    cut=p["step"]//HOLD
    rows=[]
    noises={}
    with ExitStack() as stack:
        lease=leases.Lease(run/"LEASE_audit.u8")
        stack.callback(lease.close)
        lease.check(run)
        _,L,_,_=leases.bind(stack,cpu)
        actor=model(L)
        stack.enter_context(L.torch.no_grad())
        for i,(seed,sign) in enumerate(assignments):
            folder=run/f"arm_{i}"
            done=read(run/f"DONE_{i:02d}.json")
            assert (done["seed"],done["sign"])==(seed,sign)
            trace=native.pair.load_npz(folder/"trace.npz")
            packets,commands=trace["packets"],trace["commands"]
            assert core.same(packets[:cut+1],src["states"][:cut+1])
            assert core.same(commands[:cut],src["actions"][:cut])
            assert core.same(trace["digests"][:cut],src["hold_hash"][:cut])
            assert core.same(packets[1:,117:119],commands[:-1])
            branch=native.pair.load_npz(folder/"branch.npz")
            assert native.archive_hold_digest(src,cut-1,branch["integration"])==p["last_prefix_hold"]
            assert core.same(branch["packet"],packets[cut]) and core.same(branch["carry"],trace["carries"][cut])
            assert branch["command"].tobytes().hex()==p[sign] and branch["nominal"].tobytes().hex()==p["nominal"]
            reset_actor(actor,seed)
            carry=None
            for k,packet in enumerate(packets):
                lease.check(run)
                actor.sample=k>cut
                command,carry=decision(actor,L.torch,packet,carry)
                assert core.same(carry.numpy(),trace["carries"][k])
                if k==cut:
                    assert core.same(command,branch["nominal"])
                    assert commands[k].tobytes().hex()==p[sign]
                if k>cut:
                    assert core.same(command,commands[k])
            z=trace["innovations"][cut+1:]
            noises[seed,sign]=z
            assert core.same(z,np.random.default_rng(seed).normal(size=(len(z),2)))
            assert core.same(trace["innovations"],np.asarray([item["innovations"] for item in actor.tape]))
            if len(z):
                release=native.pair.load_npz(folder/"release.npz")
                assert core.same(release["packet"],packets[cut+1]) and core.same(release["command"],commands[cut+1])
                assert core.same(release["previous"],commands[cut]) and core.same(release["innovation"],z[0])
                assert core.same(release["carry"],trace["carries"][cut+1])
            phys=np.fromfile(folder/"physical.f64",dtype="<f8").reshape(-1,domain.ROW_SIZE)
            n=len(phys)
            assert n==done["steps"] <= CAP and (run/f"STEPS_{i:02d}.u8").read_bytes()==b"\x01"*n
            assert np.array_equal(phys[:,0],np.arange(1,n+1)) and np.max(np.abs(phys[:,1]-phys[:,0]*.002))<1e-8
            assert not phys[:-1,16:].any()
            for j,row in enumerate(phys):
                if j%128==0:
                    lease.check(run)
                last=domain.check_row(row,home,limits,field,True)
                if j+1<n:
                    assert not domain.inadmissible(last)
            assert last==done["last"]
            if domain.inadmissible(last):
                outcome="boundary" if last["boundary_sides"] else "posture_domain_exit" if last["domain"] not in ([],["missing"]) else "missing"
            else:
                episode=native.pair.load_npz(folder/"episode.npz")
                assert core.same(episode["states"],packets) and core.same(episode["actions"],commands)
                assert core.same(episode["initial_native_integration"],src["initial_native_integration"])
                assert int(episode["native_counts"].sum())==n and (episode["native_counts"][:-1]==HOLD).all()
                flags=[last["raw_collision"],last["raw_arrival"],last["raw_timeout"]]
                assert sum(flags)==1 and episode["end_flags"][-1].tolist()==flags and not episode["end_flags"][:-1].any()
                outcome=("collision","arrival","timeout")[flags.index(True)]
                if outcome=="arrival":
                    assert np.linalg.norm(phys[-1,2:4]-root["goal"])<=.2
                if outcome=="timeout":
                    assert n==CAP
            rows.append(dict(seed=seed,sign=sign,physics=n,outcome=outcome))
        for seed in {s for s,_ in assignments}:
            a,b=noises[seed,"plus"],noises[seed,"minus"]
            length=min(len(a),len(b))
            assert core.same(a[:length],b[:length])
    total=sum(row["physics"] for row in rows)
    assert total<=4*CAP
    write(run/"AUDIT.json",dict(state="AUDIT_PASS",family=p["family"],step=p["step"],rows=rows,physics=total,
          independent_audit_physics=0,optimizer_updates=0))


if __name__=="__main__":
    mode,name,*args=sys.argv[1:]
    assert name in NAMES
    fixed.FILE_BYTES=FILE_BYTES
    fixed.load_plan=plan
    fixed.consumed_attempts=lambda: {
        row_id for ix,row_id in enumerate(read(fixed.authorization(name))["row_ids"])
        if (fixed.folder(name)/f"ATTEMPT_{ix:02d}.json").exists()
    }
    leases.ENTRY=ENTRY
    signal.signal(signal.SIGTERM,fixed.stop)
    if mode=="register":
        register(name)
    elif mode=="supervise":
        sys.exit(leases.supervise(name))
    elif mode=="worker":
        worker(name,int(args[0]),int(args[1]),float(args[2]))
    elif mode=="audit":
        audit(name,int(args[0]))
    elif mode=="closeout":
        report.closeout(name)
    else:
        raise ValueError(mode)

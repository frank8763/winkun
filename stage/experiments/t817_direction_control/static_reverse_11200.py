"""Inverse steering intervention on the archived two-policy collision history."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

import static_handoff_3500_carry_recovery as handoff

fixed, switch = handoff.fixed, handoff.switch
ROOT, DOC = fixed.ROOT, fixed.DOC
NAME = "static_reverse_11200"
ENTRY = Path(__file__).resolve()
AUTH = DOC / "STATIC_REVERSE_11200_AUTHORIZATION.json"
PROTOCOL = DOC / "STATIC_REVERSE_11200_PROTOCOL.md"
RUN = fixed.RUNS / NAME
SOURCE = handoff.RUN / "episode_00.npz"
SAFE = fixed.RUNS / "static_steer_11100/episode_00.npz"
FORWARD = fixed.RUNS / "static_steer_11200"
CUT, RELEASE, CAP = 112, 113, handoff.CAP
NOMINAL = "7995763f7ab0edbd"
ACTUAL = "7995763f28c0093f"
same, digest = handoff.bytes_equal, handoff.packet_sha
read, write = fixed.read, fixed.base.write


def reference():
    for path, outcome, steps in ((SOURCE, "collision", 16071), (SAFE, "arrival", 18881)):
        audit = read(path.parent / "AUDIT.json")
        row = audit["rows"][0]
        assert audit["state"] == "AUDIT_PASS" and fixed.sha(path) == row["sha256"]
        assert (row["outcome"], row["steps"]) == (outcome, steps)
    data = handoff.record(SOURCE)
    candidate = data["actions"][CUT].copy()
    candidate[1] = handoff.record(SAFE)["actions"][CUT, 1]
    assert data["actions"][CUT].tobytes().hex() == NOMINAL
    assert candidate.tobytes().hex() == ACTUAL
    return data, candidate


def register():
    assert not RUN.exists()
    base = read(handoff.AUTH)
    data, _ = reference()
    assert handoff.reset_of(data) == base["job"]["initial_contract"]
    assert data["selected"][:handoff.CUT].tolist() == [0] * handoff.CUT
    assert (data["selected"][handoff.CUT:] == 1).all()
    assert np.all(data["counts"][:RELEASE] == 100) and CAP == 23334
    inputs = dict(base["inputs"])
    deps = (handoff.AUTH, handoff.ENTRY, SOURCE, SOURCE.parent / "AUDIT.json", SAFE,
            SAFE.parent / "AUDIT.json", FORWARD / "AUDIT.json", FORWARD / "COMPARISON.json",
            DOC / "STATIC_PAPER_ROADMAP.md", PROTOCOL, ENTRY)
    inputs.update({str(path.relative_to(ROOT)): fixed.sha(path) for path in deps})
    cfg = dict(name=NAME, unit="stage-static-reverse-11200", inputs=inputs,
               row_ids=[handoff.TASK], assignment={"8": [0]}, max_native=1, max_reset_checks=1,
               max_physics=CAP, wall_seconds=240, max_cpu_pause_seconds=60, own_bytes=8*2**20,
               model=base["model"], frozen_candidate=base["frozen_candidate"], job=base["job"],
               branch_step=CUT*100, release_step=RELEASE*100, nominal=NOMINAL, actual=ACTUAL,
               prefix=data["hold_sha256"][CUT-1].tobytes().hex(),
               fork_packet=digest(data["states"][CUT]), optimizer_updates=0)
    switch.verify_inputs(cfg)
    with AUTH.open("x") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def plan(_):
    cfg = read(AUTH)
    return cfg, [dict(id=handoff.TASK, job=cfg["job"], step_cap=CAP, original_global_reset=None)], {8: [0]}


def terminal_contacts(session):
    import mujoco
    env = session.env
    names = set()
    for i in range(env.data.ncon):
        contact = env.data.contact[i]
        for geom in (contact.geom1, contact.geom2):
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom))
            if name and name.startswith(("real_circle_obs_", "real_rect_obs_")):
                names.add(name)
    return sorted(names)


def worker(slot, cpu, end):
    cfg = read(AUTH)
    ref, forced = reference()
    with ExitStack() as stack:
        lease = switch.Lease(RUN / f"LEASE_{slot}.u8")
        stack.callback(lease.close)
        lease.check(RUN)
        C, L, N, affinity = switch.bind(stack, cpu)
        C.DOC = C.OUT = RUN
        C.requests = lambda: [(handoff.TASK, None)]
        old, now, _ = handoff.actors(L, cfg)
        policies = (old, now)
        native_config = fixed.base.frozen_native_setup.install(None)
        N.start(cpu - 8, end)
        stack.callback(N.close)
        state = N.worker
        job = state["contract"]["tasks"][handoff.TASK]["job"]
        state["module"].ACTIVE = dict(state["original"])
        state["module"].ACTIVE["circle_shift_x_m"] = job.get("circle_shift_x_m", state["original"]["circle_shift_x_m"])
        charged = 0

        def guard(physical=False):
            lease.check(RUN)
            if time.time() >= end or (physical and charged >= CAP):
                raise InterruptedError("Stage time or step cap")

        class ZeroStep(Exception):
            pass

        def cancel(physical=False):
            guard(physical)
            if physical:
                raise ZeroStep

        def unexpected():
            raise AssertionError("Zero-step check reached integration")

        def session(check, charge):
            return state["owner"].Session(job, state["native"], state["create"], state["wrapper"], check, charge, old)

        def check_reset(s):
            assert fixed.reset_values(s.packet(), s.initial, s.scene, s.goal) == job["initial_contract"]
            assert tuple(s.hidden.shape) == (1, 1, 64) and not s.hidden.any()

        init = session(cancel, unexpected)
        try:
            check_reset(init)
            try:
                init.step()
            except ZeroStep:
                assert init.steps == 0 and not init.rows
            else:
                raise AssertionError("Zero-step guard not exercised")
        finally:
            init.close()
        write(RUN / f"READY_{slot}.json", dict(cpu=slot, pid=os.getpid(),
              startticks=fixed.base.service.startticks(os.getpid()), steps=0,
              resets={0: job["initial_contract"]}, affinity_filter=affinity, native_config=native_config))
        while not (RUN / "GO.json").exists():
            guard()
            time.sleep(.05)
        guard()
        write(RUN / "ATTEMPT_00.json", dict(id=handoff.TASK, reset=job["initial_contract"]))
        for actor in policies:
            actor.reset_noise()
        ledger = stack.enter_context((RUN / "STEPS_00.u8").open("xb", buffering=0))

        def charge():
            nonlocal charged
            ledger.write(b"\x01")
            charged += 1

        s = session(guard, charge)
        stack.callback(s.close)
        check_reset(s)
        carries = [s.hidden.clone() for _ in policies]
        proposals, histories = [], []
        with L.torch.no_grad():
            while not s.done():
                guard()
                k = len(s.rows)
                active = int(k >= handoff.CUT)
                other = 1 - active
                packet = s.packet()
                x = L.torch.from_numpy(packet[None])
                if k <= CUT:
                    assert s.steps == k * 100 and same(packet, ref["states"][k])
                    assert same(np.asarray(s.env._pose()[:3]), ref["poses"][k])
                    if k:
                        assert same(np.stack([h[0,0].numpy() for h in carries]), ref["carries"][k-1])
                        assert same(s.digests[-1], ref["hold_sha256"][k-1])
                s.q, s.hidden = policies[active], carries[active]
                commands = [None, None]
                shadow, _, carries[other], _ = policies[other].step(x, carries[other])
                commands[other] = shadow[0].numpy().copy()
                step = policies[active].step
                if k == RELEASE:
                    assert s.steps == 11300 and s.rows[-1][2] == 100
                    assert same(s.previous, forced) and same(packet[117:119], forced) and packet[119] == 1
                    assert same(carries[active][0,0].numpy(), ref["carries"][CUT, active])
                    check_action, _, check_carry, _ = step(x, carries[active].clone())

                def checked(inputs, hidden):
                    action, loc, h, aux = step(inputs, hidden)
                    commands[active] = action[0].numpy().copy()
                    if k <= CUT:
                        assert same(np.stack(commands), ref["proposals"][k])
                        assert same(h[0,0].numpy(), ref["carries"][k, active])
                        assert same(carries[other][0,0].numpy(), ref["carries"][k, other])
                    if k in (handoff.CUT, CUT, RELEASE):
                        evidence = dict(step=s.steps, active=handoff.POLICIES[active], packet=digest(packet),
                            carry=digest(hidden[0,0].numpy()), nominal=commands[active].tobytes().hex(),
                            previous=s.previous.tobytes().hex(), last_hold=s.digests[-1].tobytes().hex())
                        if k == CUT:
                            assert evidence["nominal"] == NOMINAL and evidence["last_hold"] == cfg["prefix"]
                            assert evidence["packet"] == cfg["fork_packet"] and same(commands[active][:1], forced[:1])
                            evidence["executed"] = ACTUAL
                        if k == RELEASE:
                            assert same(action[0].numpy(), check_action[0].numpy())
                            assert same(h[0,0].numpy(), check_carry[0,0].numpy())
                        write(RUN / {handoff.CUT:"HANDOFF.json", CUT:"BRANCH.json", RELEASE:"RELEASE.json"}[k], evidence)
                    return action, loc, h, aux

                with patch.object(policies[active], "step", checked):
                    emitted, hold = s.step(forced=forced if k == CUT else None, owner=0)
                carries[active] = s.hidden
                assert same(emitted[1], forced if k == CUT else commands[active])
                if k < CUT:
                    assert same(hold, ref["hold_sha256"][k])
                proposals.append(np.stack(commands))
                histories.append(np.stack([h[0,0].numpy().copy() for h in carries]))
        a = s.arrays()
        assert charged == s.steps <= CAP and charged > CUT * 100
        path = RUN / "episode_00.npz"
        with path.open("xb") as f:
            np.savez(f, states=a["states"], poses=a["poses"], counts=a["native_counts"], actions=a["actions"],
                flags=a["end_flags"], last_pose=a["next_poses"][-1], initial=s.initial, scene=np.array(s.scene),
                goal=s.goal, integration=a["final_native_integration"], hold_sha256=np.asarray(s.digests),
                proposals=np.asarray(proposals), carries=np.asarray(histories))
        write(RUN / "DONE_00.json", dict(id=handoff.TASK, steps=charged, sha256=fixed.sha(path),
              outcome=handoff.outcome(handoff.record(path)), contacts=terminal_contacts(s)))


def audit(cpu):
    ref, forced = reference()
    cfg = read(AUTH)
    with ExitStack() as stack:
        lease = switch.Lease(RUN / "LEASE_audit.u8")
        stack.callback(lease.close)
        lease.check(RUN)
        _, L, _, _ = switch.bind(stack, cpu)
        old, now, _ = handoff.actors(L, cfg)
        path = RUN / "episode_00.npz"
        a = handoff.record(path)
        done = read(RUN / "DONE_00.json")
        assert done["sha256"] == fixed.sha(path) and handoff.reset_of(a) == handoff.reset_of(ref)
        for key in ("states","poses","carries","proposals"):
            assert same(a[key][:CUT+1], ref[key][:CUT+1]), key
        for key in ("actions","hold_sha256","flags","counts"):
            assert same(a[key][:CUT], ref[key][:CUT]), key
        assert int(a["counts"][:CUT].sum()) == 11200 and not a["flags"][:-1].any()
        assert same(a["states"][1:,117:119], a["actions"][:-1])
        assert (a["counts"][:-1] == 100).all() and 0 < a["counts"][-1] <= 100
        states = [L.torch.zeros((1,1,64), dtype=L.torch.float64) for _ in (old, now)]
        with L.torch.no_grad():
            for k, packet in enumerate(a["states"]):
                lease.check(RUN)
                active = int(k >= handoff.CUT)
                before = digest(states[active][0,0].numpy())
                for ix, actor in enumerate((old, now)):
                    u, _, states[ix], _ = actor.step(L.torch.from_numpy(packet[None]), states[ix])
                    assert same(u[0].numpy(), a["proposals"][k,ix])
                    assert same(states[ix][0,0].numpy(), a["carries"][k,ix])
                nominal = a["proposals"][k,active]
                assert same(a["actions"][k], forced if k == CUT else nominal)
                if k in (handoff.CUT,CUT,RELEASE):
                    gate = read(RUN / {handoff.CUT:"HANDOFF.json",CUT:"BRANCH.json",RELEASE:"RELEASE.json"}[k])
                    assert gate["step"] == 100*k and gate["carry"] == before
                    assert gate["packet"] == digest(packet) and gate["nominal"] == nominal.tobytes().hex()
                    assert gate["previous"] == a["actions"][k-1].tobytes().hex()
                    assert gate["last_hold"] == a["hold_sha256"][k-1].tobytes().hex()
                    assert gate["active"] == handoff.POLICIES[active]
                    if k == CUT:
                        assert gate["executed"] == ACTUAL and gate["nominal"] == NOMINAL
                    if k == RELEASE:
                        assert gate["previous"] == ACTUAL and packet[119] == 1
        steps = int(a["counts"].sum())
        assert done["steps"] == steps <= CAP and (RUN / "STEPS_00.u8").read_bytes() == b"\x01"*steps
        assert handoff.outcome(a) == done["outcome"]
        write(RUN / "AUDIT.json", dict(state="AUDIT_PASS", physics=steps, row=done,
              remaining_m=float(np.linalg.norm(a["last_pose"][:2]-a["goal"])),
              release_checked=len(a["states"]) > RELEASE, zero_reset_checks=1, optimizer_updates=0,
              independent_audit_physics=0))


if __name__ == "__main__":
    switch.ENTRY = ENTRY
    fixed.authorization = lambda _: AUTH
    fixed.folder = lambda _: RUN
    fixed.load_plan = plan
    fixed.consumed_attempts = lambda: {handoff.TASK: True} if (RUN / "ATTEMPT_00.json").exists() else {}
    signal.signal(signal.SIGTERM, fixed.stop)
    mode, *args = sys.argv[1:]
    if mode == "register":
        register()
    elif mode == "supervise":
        sys.exit(switch.supervise(NAME))
    elif mode == "worker":
        worker(int(args[1]), int(args[2]), float(args[3]))
    elif mode == "audit":
        audit(int(args[1]))
    elif mode == "closeout":
        handoff.guarded.finish.report.closeout(NAME)
    else:
        raise ValueError(mode)

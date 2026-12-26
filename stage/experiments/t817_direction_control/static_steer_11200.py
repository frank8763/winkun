"""One additional steering hold on the audited static recovery trajectory."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

import static_steer_11100 as earlier

prior = earlier.prior

fixed, switch = prior.fixed, prior.switch
ROOT, DOC = fixed.ROOT, fixed.DOC
ENTRY = Path(__file__).resolve()
NAME = "static_steer_11200"
RUN = fixed.RUNS / NAME
AUTH = DOC / "STATIC_STEER_11200_AUTHORIZATION.json"
PROTOCOL = DOC / "STATIC_STEER_11200_PROTOCOL.md"
SOURCE_ROOT = fixed.RUNS / "static_handoff_3500_carry_recovery"
SOURCE = SOURCE_ROOT / "episode_00.npz"
ANCHOR = earlier.RUN / "episode_00.npz"
TASK = prior.TASK
CAP = prior.CAP
CUT = 112
BRANCH_STEP = 11200
RELEASE_STEP = 11300
NOMINAL = "8cb6703f28c0093f"
EXECUTED = "8cb6703f7ab0edbd"
PREFIX = "5a8820dd4574c92d0809824ee777a36fe3cbfe09fda30f2fd4bbacce8d7952c7"
PACKET = "ba08df72031c054fe9759bdba0208af7e863da6ab0ff62219a4bc6306b0402ac"
same = prior.bytes_equal
read = fixed.read
write = fixed.base.write

switch.ENTRY = ENTRY
fixed.folder = lambda _: RUN
fixed.authorization = lambda _: AUTH
fixed.consumed_attempts = lambda: {TASK: next(iter(RUN.glob("ATTEMPT_*.json")))} if any(
    RUN.glob("ATTEMPT_*.json")) else {}


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def reference():
    previous = read(earlier.RUN / "AUDIT.json")
    row, = previous["rows"]
    assert previous["state"] == "AUDIT_PASS" and row["outcome"] == "arrival" and row["steps"] == 18881
    assert fixed.sha(ANCHOR) == row["sha256"]
    controls = prior.record(ANCHOR)
    zero = np.zeros_like(controls["carries"][:1])
    controls["hidden_before"] = np.concatenate((zero, controls["carries"][:-1]))
    changed = np.flatnonzero(np.any(controls["actions"] != controls["proposed"], axis=1))
    assert changed.tolist() == [earlier.CUT]
    assert len(controls["states"]) > CUT + 1 and np.all(controls["counts"][:CUT + 1] == 100)
    assert controls["flags"][-1].tolist() == [0, 1, 0]
    assert controls["actions"][CUT].tobytes().hex() == NOMINAL
    assert digest(controls["states"][CUT]) == PACKET
    assert controls["hold_sha256"][CUT - 1].tobytes().hex() == PREFIX
    return controls


def replacement():
    # Keep drive bytes from the same-history T501 proposal.
    return np.frombuffer(bytes.fromhex(EXECUTED), dtype="<f4").copy()


def register():
    assert not AUTH.exists() and not RUN.exists()
    controls = reference()
    previous_audit = read(SOURCE_ROOT / "AUDIT.json")
    donor = next(row for row in previous_audit["rows"] if row["id"] == "T501_to_T786")
    assert previous_audit["state"] == "AUDIT_PASS" and fixed.sha(SOURCE) == donor["sha256"]
    with np.load(SOURCE, allow_pickle=False) as raw:
        assert int(raw["counts"][:CUT].sum()) == BRANCH_STEP
        target = np.array([controls["actions"][CUT, 0], raw["actions"][CUT, 1]], dtype="<f4")
        assert target.tobytes().hex() == EXECUTED
    prior_cfg = read(earlier.AUTH)
    refs = read(prior.PANEL)
    job = prior_cfg["job"]
    assert prior.reset_of(controls) == job["initial_contract"]
    assert job["case"]["step_cap"] == CAP == 23334
    deps = (ENTRY, PROTOCOL, earlier.ENTRY, earlier.AUTH, earlier.RUN / "AUDIT.json",
            prior.ENTRY, prior.AUTH, prior.PANEL, ANCHOR,
            SOURCE, SOURCE_ROOT / "AUDIT.json", Path(job["exact_snapshot"]),
            Path(switch.__file__))
    inputs = {**prior_cfg["inputs"], **{str(f.relative_to(ROOT)): fixed.sha(f) for f in deps}}
    cfg = dict(name=NAME, unit="stage-static-steer-11200", row_ids=[TASK],
               assignment={8: [0]}, model=refs["base_policy_hash"], job=job, inputs=inputs,
               native_command=EXECUTED, nominal_command=NOMINAL, max_native=1,
               max_reset_checks=1, max_physics=CAP, wall_seconds=240,
               max_cpu_pause_seconds=60, own_bytes=8 * 2**20, optimizer_updates=0)
    write(AUTH, cfg)
    print("Locked one original-reset T501 trial, maximum 23334 physics steps", flush=True)


def load_plan(_):
    cfg = read(AUTH)
    return cfg, [dict(id=TASK, job=cfg["job"], step_cap=CAP, original_global_reset=None)], {8: [0]}


fixed.load_plan = load_plan


def frozen_actor(C, L, cfg):
    contract = C.read(C.BASE)
    actor = L.M.L.frozen(contract, contract["initial"]["path"])
    assert actor.phash() == cfg["model"]
    actor.sample = False
    actor.rng = None
    actor.reset_noise()
    return actor


def run_trial(slot, cpu, end):
    cfg = read(AUTH)
    ref = reference()
    lease = switch.Lease(RUN / f"LEASE_{slot}.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        lease.check(RUN)
        C, L, N, affinity = switch.bind(stack, cpu)
        C.DOC = C.OUT = RUN
        actor = frozen_actor(C, L, cfg)
        config = fixed.base.frozen_native_setup.install(None)
        N.start(cpu - 8, end)
        stack.callback(N.close)
        state = N.worker
        job = state["contract"]["tasks"][TASK]["job"]

        def guard(physical=False):
            lease.check(RUN)
            if time.time() >= end:
                raise TimeoutError("Static single-hold deadline")

        class ZeroStep(Exception):
            pass

        def cancel(physical=False):
            guard(physical)
            if physical:
                raise ZeroStep

        def wrong_step():
            raise AssertionError("A zero-step check reached native integration")

        init = state["owner"].Session(job, state["native"], state["create"], state["wrapper"],
                                      cancel, wrong_step, actor)
        try:
            assert prior.reset_of(dict(states=np.array([init.packet()]), initial=init.initial,
                                       scene=np.array(init.scene), goal=init.goal)) == job["initial_contract"]
            try:
                init.step()
            except ZeroStep:
                assert not init.rows and init.steps == 0
                assert same(actor.tape[-1]["raw_actions"].clip(-1, 1).astype(np.float32), ref["actions"][0])
            else:
                raise AssertionError("Zero-step cancellation failed")
        finally:
            init.close()
        write(RUN / f"READY_{slot}.json", dict(
            cpu=slot, pid=os.getpid(), startticks=fixed.base.service.startticks(os.getpid()), steps=0,
            resets={0: job["initial_contract"]}, affinity_filter=affinity, native_config=config))
        while not (RUN / "GO.json").exists():
            guard()
            time.sleep(.05)
        write(RUN / "ATTEMPT_00.json", dict(id=TASK, cpu=slot, reset=job["initial_contract"]))
        nominal_rows, carry_rows = [], []
        with (RUN / "STEPS_00.u8").open("xb", buffering=0) as ledger:
            session = state["owner"].Session(job, state["native"], state["create"], state["wrapper"],
                                             guard, lambda: ledger.write(b"\x01"), actor)
            stack.callback(session.close)
            original_step = actor.step
            while not session.done():
                guard()
                k = len(session.rows)
                packet = session.packet()
                if k <= CUT:
                    assert session.steps == k * 100 and same(packet, ref["states"][k]), (k, "prefix packet")
                    assert same(np.asarray(session.env._pose()[:3]), ref["poses"][k]), (k, "prefix pose")
                    assert same(session.hidden[0, 0].numpy(), ref["hidden_before"][k]), (k, "prefix carry")
                if k == CUT + 1:
                    assert session.steps == RELEASE_STEP
                    assert session.rows[-1][2] == 100 and same(packet[117:119], replacement())
                    assert packet[119] == 1.0 and same(session.previous, replacement())
                    assert same(session.hidden[0, 0].numpy(), carry_rows[-1])
                    write(RUN / "RELEASE.json", dict(step=session.steps, packet=digest(packet),
                          carry=digest(session.hidden[0,0].numpy()), last_action=EXECUTED, hold_steps=100))

                def checked(packet_input, hidden):
                    action, loc, carry, aux = original_step(packet_input, hidden)
                    live = action[0].numpy().copy()
                    if k <= CUT:
                        assert same(live, ref["proposed"][k]), (k, "prefix proposal")
                    if k == CUT:
                        assert session.digests[-1].tobytes().hex() == PREFIX
                        assert digest(packet) == PACKET and live.tobytes().hex() == NOMINAL
                        assert same(live[:1], replacement()[:1])
                        write(RUN / "BRANCH.json", dict(step=session.steps, packet=PACKET, hold=PREFIX,
                              carry=digest(hidden[0,0].numpy()), nominal=NOMINAL, actual=EXECUTED))
                    nominal_rows.append(live)
                    carry_rows.append(carry[0, 0].numpy().copy())
                    return action, loc, carry, aux

                forced = None
                if k == earlier.CUT:
                    forced = ref["actions"][k]
                    assert forced.tobytes().hex() == earlier.EXECUTED
                elif k == CUT:
                    forced = replacement()
                with patch.object(actor, "step", checked):
                    emitted, summary = session.step(forced=forced)
                if k < CUT:
                    assert same(emitted[1], ref["actions"][k]), (k, "prefix execution")
                if k < CUT:
                    assert same(summary, ref["hold_sha256"][k]), (k, "prefix hold")
                if k == CUT:
                    assert same(emitted[1], replacement())
            a = session.arrays()
            assert (RUN / "BRANCH.json").exists() and session.steps <= CAP
            if len(a["states"]) > CUT + 1:
                assert (RUN / "RELEASE.json").exists()
            import mujoco
            env = session.env
            contact_names = set()
            for i in range(env.data.ncon):
                contact = env.data.contact[i]
                for index in (contact.geom1, contact.geom2):
                    name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(index))
                    if name and name.startswith(("real_circle_obs_", "real_rect_obs_")):
                        contact_names.add(name)
            path = RUN / "episode_00.npz"
            with path.open("xb") as stream:
                np.savez(stream, states=a["states"], counts=a["native_counts"], actions=a["actions"],
                         flags=a["end_flags"], poses=a["poses"], last_pose=a["next_poses"][-1],
                         initial=session.initial, integration=a["final_native_integration"], goal=session.goal,
                         scene=np.array(session.scene), hold_sha256=np.asarray(session.digests),
                         proposed=np.asarray(nominal_rows), carries=np.asarray(carry_rows))
        assert (RUN / "STEPS_00.u8").stat().st_size == session.steps
        write(RUN / "DONE_00.json", dict(id=TASK, steps=session.steps, sha256=fixed.sha(path),
              outcome=prior.outcome(prior.record(path)), contacts=sorted(contact_names)))


def audit(cpu):
    cfg = read(AUTH)
    ref = reference()
    path = RUN / "episode_00.npz"
    recorded = prior.record(path)
    done = read(RUN / "DONE_00.json")
    lease = switch.Lease(RUN / "LEASE_audit.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        lease.check(RUN)
        C, L, _, _ = switch.bind(stack, cpu)
        actor = frozen_actor(C, L, cfg)
        assert prior.reset_of(recorded) == cfg["job"]["initial_contract"]
        assert fixed.sha(path) == done["sha256"]
        assert not recorded["flags"][:-1].any()
        assert same(recorded["states"][1:,117:119], recorded["actions"][:-1])
        for key in ("states", "actions", "poses", "flags", "counts", "hold_sha256"):
            assert same(recorded[key][:CUT], ref[key][:CUT]), key
        assert same(recorded["states"][CUT], ref["states"][CUT])
        assert same(recorded["poses"][CUT], ref["poses"][CUT])
        assert 0 < recorded["counts"].min() <= recorded["counts"].max() <= 100
        steps = int(recorded["counts"].sum())
        assert steps == done["steps"] <= CAP
        assert prior.outcome(recorded) == done["outcome"]
        assert (RUN / "STEPS_00.u8").read_bytes() == b"\x01" * steps
        branch = read(RUN / "BRANCH.json")
        assert int(recorded["counts"][:CUT].sum()) == branch["step"] == BRANCH_STEP
        assert branch["actual"] == EXECUTED and branch["nominal"] == NOMINAL
        assert branch["packet"] == PACKET == digest(recorded["states"][CUT])
        assert branch["hold"] == PREFIX == recorded["hold_sha256"][CUT - 1].tobytes().hex()
        assert branch["carry"] == digest(ref["hidden_before"][CUT])
        release = None
        if len(recorded["states"]) > CUT + 1:
            release = read(RUN / "RELEASE.json")
            assert release["step"] == int(recorded["counts"][:CUT + 1].sum()) == RELEASE_STEP
            assert release["hold_steps"] == recorded["counts"][CUT] == 100
            assert release["packet"] == digest(recorded["states"][CUT + 1])
            assert release["carry"] == digest(recorded["carries"][CUT])
            assert release["last_action"] == EXECUTED and recorded["states"][CUT + 1, 119] == 1
        else:
            assert not (RUN / "RELEASE.json").exists()
        h = L.torch.zeros((1, 1, 64), dtype=L.torch.float64)
        with L.torch.no_grad():
            for k, packet in enumerate(recorded["states"]):
                lease.check(RUN)
                action, _, h, _ = actor.step(L.torch.from_numpy(packet[None]), h)
                live = action[0].numpy()
                assert same(live, recorded["proposed"][k])
                assert same(h[0, 0].numpy(), recorded["carries"][k])
                expected = live
                if k == earlier.CUT:
                    expected = ref["actions"][k]
                elif k == CUT:
                    expected = replacement()
                assert same(recorded["actions"][k], expected)
        row = dict(**done, branch=branch, release=release,
                   remaining_m=float(np.linalg.norm(recorded["last_pose"][:2] - recorded["goal"])))
        write(RUN / "AUDIT.json", dict(state="AUDIT_PASS", rows=[row], physics=steps,
                    zero_reset_checks=1, independent_audit_physics=0, optimizer_updates=0))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, fixed.stop)
    mode, *args = sys.argv[1:]
    if mode == "register":
        register()
    elif mode == "supervise":
        sys.exit(switch.supervise(NAME))
    elif mode == "worker":
        _, slot, cpu, end = args
        run_trial(int(slot), int(cpu), float(end))
    elif mode == "audit":
        audit(int(args[1]))
    else:
        raise ValueError(mode)

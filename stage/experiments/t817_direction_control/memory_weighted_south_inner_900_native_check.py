"""Check the actual native handoff code with archived packets and a fake clock."""

import inspect
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

import memory_weighted_south_inner_900_native as entry


registered, cycle, core, replay = entry.registered, entry.cycle, entry.core, entry.replay
FORK, HOLD, STEP = entry.FORK, entry.HOLD, entry.FORK_STEP


def flipped(array):
    changed = array.copy()
    changed.reshape(-1).view(np.uint8)[0] ^= 1
    return changed


class ArchiveSession:
    """Advance only arrays from the archive, with a synthetic end integral."""

    def __init__(self, source, integral, hold_digest):
        self.source, self.integral, self.hold_digest = source, integral, hold_digest
        self.steps = 0
        self.env = SimpleNamespace(step_count=0, data=SimpleNamespace(time=0.0))
        self.previous = np.zeros(2, dtype=np.float32)
        self.w = SimpleNamespace(get=lambda _: tuple(self.source["episode"][key][self.steps//HOLD]
                                                     for key in entry.HISTORY))
        self.digests = []
        self.overrides = {}
        self.calls = []

    def packet(self):
        packet = self.source["trace"]["packets"][self.steps//HOLD]
        return self.overrides.get("packet", packet)

    def done(self):
        return self.overrides.get("done", False)

    def integration(self, _env):
        if self.steps == STEP-HOLD:
            return self.source["fork"]["integration"]
        assert self.steps == STEP
        return self.overrides.get("integration", self.integral)

    def emit(self, packet, action):
        k = self.steps//HOLD
        self.calls.append((k, packet.copy(), action.copy()))
        if k == FORK:
            return
        assert core.same(packet, self.source["trace"]["packets"][k])
        assert core.same(action, self.source["trace"]["actions"][k])
        self.previous = action.copy()
        self.steps += HOLD
        self.env.step_count = self.steps
        self.env.data.time = self.source["fork"]["clock_s"].item() if k == FORK-2 else self.steps*.002
        digest = self.hold_digest if k == FORK-1 else self.source["trace"]["digests"][k]
        self.digests.append(digest.copy())


SCENARIOS = {
    "integration": "step_900_integration_digest",
    "hold_digest": "hold_8_digest",
    "clock": "handoff_clock",
    "previous_command": "previous_command",
    "history_pose": "handoff_history_poses",
    "history_goal": "handoff_history_goals",
    "history_time": "handoff_history_times",
    "packet": "first_packet",
    "hidden_before": "hidden_before_packet_9",
    "hidden_after": "hidden_after_packet_9",
    "first_command": "first_command",
    "terminal": "handoff_step_or_terminal",
    "step_counter": "handoff_step_or_terminal",
}


def run_case(source, arm, expected, actor, torch, integral, defect):
    digest = np.frombuffer(bytes.fromhex(arm["hold_8_sha256"]), dtype=np.uint8)
    session = ArchiveSession(source, integral, digest)
    saves = {}
    forwarded = []
    guard = lambda: None

    def advance(packet, hidden):
        forwarded.append(packet.copy())
        action, updated = replay.step_actor(actor, torch, packet, hidden)
        if defect == "hidden_after":
            updated = torch.from_numpy(flipped(updated.numpy()))
        if defect == "first_command":
            action = flipped(action)
        return action, updated

    def save(name, state):
        saves[name] = state

    with torch.inference_mode():
        hidden = entry.replay_prefix(session, source, actor, torch, session.integration, session.emit, guard)
        assert len(session.calls) == FORK and session.steps == STEP
        if defect == "integration":
            session.overrides["integration"] = flipped(integral)
        elif defect == "hold_digest":
            session.digests[-1] = flipped(digest)
        elif defect == "clock":
            session.env.data.time += .002
        elif defect == "previous_command":
            session.previous = flipped(session.previous)
        elif defect in ("history_pose", "history_goal", "history_time"):
            histories = list(session.w.get(session.env))
            i = ("history_pose", "history_goal", "history_time").index(defect)
            histories[i] = flipped(histories[i])
            session.w.get = lambda _: histories
        elif defect == "packet":
            session.overrides["packet"] = flipped(session.packet())
        elif defect == "hidden_before":
            hidden = torch.from_numpy(flipped(hidden.numpy()))
        elif defect == "terminal":
            session.overrides["done"] = True
        elif defect == "step_counter":
            session.env.step_count += 1
        try:
            entry.dispatch_handoff(session, source, arm, expected, hidden, session.integration, advance,
                                   session.emit, save, guard)
        except entry.ContractViolation as exc:
            assert defect in SCENARIOS and str(exc) == SCENARIOS[defect]
            assert len(session.calls) == FORK and "fork.npz" not in saves
            assert len(forwarded) == int(defect in ("hidden_after", "first_command"))
            return dict(case=defect, stopped_at=str(exc), first_command_dispatches=0)
    assert defect is None and len(forwarded) == 1 and len(session.calls) == FORK + 1
    assert session.calls[-1][0] == FORK
    assert core.same(session.calls[-1][2], np.asarray(expected["first_drive_steer"], dtype=np.float32))
    assert "fork.npz" in saves and "FAILED_HANDOFF.npz" not in saves
    return dict(case="valid_fixture", first_command_dispatches=1,
                first_command_sha256=core.sha(session.calls[-1][2].tobytes()))


def exact_native_inputs(auth, factory_sources):
    from t665_native import Base

    parent = cycle.read(registered.PARENT/"AUTHORIZATION.json")["inputs_sha256"]
    helpers = {name: digest for name, digest in parent.items()
               if name.startswith(("stage/experiments/", "stage/runtime/"))
               or name in auth["height_domain"].values()}
    helpers.update(factory_sources["runtime_hashes"])
    paths = {entry.ENTRY, Path(__file__).resolve(), Path(replay.__file__),
             entry.pair.volume.ENTRY, cycle.READBACK,
             cycle.ROOT/"stage/docs/closeout_20261202/cfs_closed_loop/DEPENDENCY_DIAGNOSIS.json",
             cycle.ROOT/"stage/experiments/t295_hindsight_support/run.py",
             *(cycle.ROOT/"stage/experiments/t331_policy_prefix_retry"/name
               for name in ("recorder.py", "ui_adapter.py", "session_base.py")),
             *cycle.ROOT.glob("stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/assets/*.json")}
    step = Base.F.FieldSession.step
    for function in (step, step.__globals__["digest"], Base.E.N.K.R.integration, Base.C.CANONICAL_SETUP):
        paths.add(Path(inspect.getsourcefile(function)).resolve())
    for module in tuple(sys.modules.values()):
        path = Path(str(getattr(module, "__file__", ""))).resolve()
        if path.is_relative_to(cycle.ROOT) and path.suffix == ".py" and path.is_file():
            paths.add(path)
    for path in paths:
        name = registered.rel(path)
        assert not any(word in name for word in cycle.FORBIDDEN)
        helpers.setdefault(name, cycle.file_sha(path))
    for name, sha in helpers.items():
        assert not any(word in name for word in cycle.FORBIDDEN)
        assert cycle.file_sha(cycle.ROOT/name) == sha, name
        assert auth["inputs_sha256"].get(name, sha) == sha, name
    return dict(sorted((name, sha) for name, sha in helpers.items() if name not in auth["inputs_sha256"]))


def verify():
    registered.quiet()
    assert not any(path.exists() for path in (entry.INPUT_LOCK, entry.VERIFICATION, entry.LAUNCH_AUTHORIZATION))
    auth = cycle.read(registered.REGISTRATION)
    receipt = cycle.read(entry.DOC/"PREFLIGHT.json")
    assert receipt["registration_sha256"] == cycle.file_sha(registered.REGISTRATION)
    for name, sha in auth["inputs_sha256"].items():
        assert not any(word in name for word in cycle.FORBIDDEN)
        assert cycle.file_sha(cycle.ROOT/name) == sha, name
    _, logic, _, factory = registered.modules()
    os.sched_setaffinity(0, {14})
    path = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert int((path/"memory.max").read_text()) == auth["memory_max_bytes"]
    assert int((path/"memory.swap.max").read_text()) == auth["swap_max_bytes"]
    isolated = core.supervisor.wait_for_clear_cores(time.time() + auth["admission_limit_s"])
    replay.install_offline_guard(logic)
    runtime = factory.install(logic)
    assert runtime["factory_code_unchanged"] and not runtime["sealed_data_read"]
    _, sources, arms = registered.paired_inputs()
    assert arms == auth["arms"]
    actors, backbone = registered.load_actors(logic, auth, sources)
    assert backbone == receipt["fixed_backbone_sha256"]
    replay.check_final_hold()
    pins = exact_native_inputs(auth, runtime)
    lock = dict(state="NATIVE_INPUTS_LOCKED", registration_sha256=cycle.file_sha(registered.REGISTRATION),
                preflight_sha256=cycle.file_sha(entry.DOC/"PREFLIGHT.json"), runtime_versions=entry.runtime_versions(),
                native_inputs_sha256=pins)
    evidence = []
    for source, arm, expected, actor in zip(sources, arms, receipt["arms"], reversed(actors), strict=True):
        core.supervisor.check_resources()
        # There is no archived 900-step integration snapshot. Build a separate
        # accepted fixture with the archived 800 array and an adjusted clock.
        integral = source["fork"]["integration"].copy()
        integral[0] = STEP*.002
        digest = entry.native.archive_hold_digest(source["episode"], FORK-1, integral)
        assert digest != arm["hold_8_sha256"]
        fixture = dict(arm, hold_8_sha256=digest)
        cases = [run_case(source, fixture, expected, actor, logic.L.torch, integral, defect)
                 for defect in (None, *SCENARIOS)]
        evidence.append(dict(arm=arm["arm"], archived_packet_sha256=expected["packet_9_sha256"],
                             fixture_hold_8_sha256=digest, cases=cases))
    registered.quiet()
    cycle.write(entry.INPUT_LOCK, lock)
    entry.locked_inputs()
    cycle.write(entry.VERIFICATION, dict(state="NATIVE_ENTRY_ZERO_PHYSICS_PASS",
        input_lock_sha256=cycle.file_sha(entry.INPUT_LOCK),
        original_inputs=len(auth["inputs_sha256"]), additional_native_inputs=len(pins),
        mock_only_dispatches=2, intercepted_first_commands=2*len(SCENARIOS),
        native_initializations=0, native_physics_steps=0, optimizer_updates=0,
        integration_fixture="synthetic_900_from_archived_800", smt_isolation_seconds=isolated, arms=evidence))
    try:
        entry.launch_contract()
    except entry.ContractViolation as exc:
        assert str(exc) == "native_launch_not_authorized"
    else:
        raise AssertionError("Native launch must still require authorization")
    print(f"Native input lock: {len(pins)} additional paths; zero-physics dispatch: "
          f"2 accepted fixtures, {2*len(SCENARIOS)} blocked first commands.")


if __name__ == "__main__":
    assert len(sys.argv) == 1
    verify()

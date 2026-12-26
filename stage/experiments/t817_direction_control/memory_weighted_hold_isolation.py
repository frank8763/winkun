"""Verify the real hold boundary with a synthetic clock and audit the censored archive."""

import argparse
import ast
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
import memory_weighted_hold_guard as guard_module

DOC = core.DOC / "hold_isolation"
RUN = core.BASE_RUN / DOC.name
SOUTH = core.DOC / "south_endpoint_control"
SOUTH_RUN = core.BASE_RUN / SOUTH.name
HOLD_SOURCE = core.ROOT / "stage/experiments/t381_native_mppi_teacher/run.py"
SUPERVISOR = core.supervisor


class Clock:
    def __init__(self):
        self.now = 0.

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds


def original_hold_loop():
    tree = ast.parse(HOLD_SOURCE.read_text())
    session = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Session")
    step = next(node for node in session.body if isinstance(node, ast.FunctionDef) and node.name == "step")
    hold, = (node for node in step.body if isinstance(node, ast.For))
    assert ast.unparse(hold.body[0]) == "self.guard(physical=True)"
    assert "self.native.step_checked" in ast.unparse(hold.body[1])
    return compile(ast.Module(body=[hold], type_ignores=[]), str(HOLD_SOURCE), "exec")


def synthetic_hold(loop, conflicts, cutoff, audit=False):
    clock = Clock()
    events = []

    def overlaps():
        busy = any(start <= clock.now < stop for start, stop in conflicts)
        return {"synthetic": [1] if busy else []}

    def step(_env, action):
        assert action == (.5, -.25) and not overlaps()["synthetic"]
        events.append(clock.now)
        clock.now += .25
        return None, 0., False, False, {}

    with patch.object(guard_module, "time", clock), patch.object(SUPERVISOR, "time", clock):
        with patch.object(SUPERVISOR, "overlapping_pids", overlaps):
            guard = guard_module.make_guard(cutoff, audit=audit)
            state = SimpleNamespace(guard=guard, native=SimpleNamespace(step_checked=step), env=None,
                                    steps=0, cap=8, physics=lambda: None, done=lambda: False)
            try:
                exec(loop, {"self":state, "action":(.5, -.25)})
                stop = "complete"
            except TimeoutError:
                stop = "deadline"
            except RuntimeError as error:
                if str(error) != "Audit cannot advance physical simulation":
                    raise
                stop = "audit_guard"
    assert state.steps == len(events)
    return dict(stop=stop, synthetic_steps_at_s=events, wall_s=clock.now, absolute_cutoff_s=cutoff)


def partial_audit(auth, audit, check):
    archived = core.read(SOUTH / "EXECUTION.json")
    assert archived["state"] == "INCOMPLETE" and set(archived["roles"]) == {"main"}
    assert core.read(SOUTH / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    path = SOUTH_RUN / "partial.npz"
    assert core.sha(path.read_bytes()) == auth["partial_sha256"]
    identity = core.read(SOUTH_RUN / "RESET.json")
    counts = core.read(SOUTH_RUN / "partial.json")
    assert counts["error"].startswith("PHYSICAL_CORE_OVERLAP")
    with np.load(path, allow_pickle=False) as data:
        record = dict(data)
    states, commands = record["states"], record["actions"]
    complete = int(record["native_counts"].sum())
    assert states.shape == (70,120) and commands.shape == (70,2)
    assert complete == 7000 and counts["steps"] == 7075 and counts["finished_decisions"] == 70
    assert (record["native_counts"] == 100).all() and not record["end_flags"].any()
    assert record["hold_hash"].shape == (70,32)
    assert core.same(record["next_states"][:-1], states[1:])
    assert core.same(states[1:,117:119], commands[:-1])
    assert core.sha(states[0].tobytes()) == identity["initial120_sha256"]
    assert core.sha(record["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert core.same(record["actual_integration"], record["final_native_integration"])
    assert abs(record["actual_integration"][0] - (counts["steps"] * .002)) < 1e-8
    assert record["actual_packet"][112] == np.float32(1. - counts["steps"]/34697.)

    from g_seed0_pressure import modules
    _, logic, _, _ = modules()
    logic.Native.start = logic.Native.collect = core.forbid
    keep, adapt, _ = core.load_models(logic, auth)
    torch = logic.L.torch
    mix = core.Mixture(torch,keep,adapt)
    carry = None
    keep.reset_noise()
    keep.sample = False
    with torch.no_grad():
        for state, observed in zip(states, commands, strict=True):
            check()
            if audit:
                out, _, carry, _ = keep.step(torch.from_numpy(state[None]), carry)
                result = out[0].numpy()
            else:
                result = mix.commands(state)[0]
            assert core.same(result, observed)
    return dict(full_commands_verified=len(commands), observed_physics_steps=counts["steps"],
                complete_holds_physics=complete, partial_hold_physics=counts["steps"]-complete,
                terminal_missing=1, source_sha256=auth["partial_sha256"])


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    cutoff = min(auth["stop_epoch"], time.time()+limit) - 5.
    check = guard_module.make_guard(cutoff, audit=True)
    loop = original_hold_loop()
    ordinary = synthetic_hold(loop, [], 50.)
    resumed = synthetic_hold(loop, [(.75, 4.), (24., 27.)], 70.)
    censored = synthetic_hold(loop, [(.75, 50.)], 15.)
    blocked_audit = synthetic_hold(loop, [], 50., audit=True)
    assert ordinary["stop"] == "complete" and ordinary["synthetic_steps_at_s"] == [i*.25 for i in range(8)]
    assert resumed["stop"] == "complete" and resumed["synthetic_steps_at_s"] == [.0,.25,.5,57.,57.25,57.5,57.75,58.]
    assert censored == dict(stop="deadline", synthetic_steps_at_s=[.0,.25,.5], wall_s=15., absolute_cutoff_s=15.)
    assert blocked_audit["stop"] == "audit_guard" and not blocked_audit["synthetic_steps_at_s"]
    check()
    partial = partial_audit(auth, audit, check)
    return dict(state="HOLD_ISOLATION_SYNTHETIC_AND_PARTIAL_AUDIT_PASS", partial=partial,
                synthetic=dict(ordinary=ordinary, resumed=resumed, censored=censored, audit=blocked_audit),
                native=0, native_physics_steps=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth,args.audit))

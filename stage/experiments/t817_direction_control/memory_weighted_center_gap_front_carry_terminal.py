"""Diagnose a single recurrent-state reset on the fixed center-gap training route."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
import memory_weighted_right_entry_carry_terminal as recurrent
from memory_weighted_center_gap_endpoint import scene_opener
from memory_weighted_endpoint_qualification import capture_partial, pack
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "center_gap_front_carry_terminal"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
CUT = 43


def collect(auth, root, proof, original, alternate, logic, factory, mix, guard, deadline):
    folder = RUN / "factory"
    folder.mkdir()
    logic.L.make_actor = lambda: None
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    assert worker["actor"] is None
    job, = core.jobs(dict(roots=[root]))
    charged = 0

    def charge():
        nonlocal charged
        charged += 1
        assert charged <= auth["max_physics"]

    session = None
    try:
        guard()
        session = scene_opener(root, proof)(session_type, worker, job, guard, charge)
        assert core.inspect_reset(session) == auth["identity"]
        assert session.cap == root["cap"] and session.steps == 0 and not session.env._collision()
        integration = worker["owner"].E.N.K.R.integration

        def verify_state(decision):
            assert session.steps == charged == decision * 100
            assert core.same(np.asarray(session.digests), alternate["hold_hash"][:decision])
            if decision == CUT:
                assert core.same(integration(session.env), alternate["matched_integration"])
            else:
                assert core.same(integration(session.env), alternate["final_native_integration"])
                assert core.same(session.packet(), alternate["next_states"][CUT])

        core.write(RUN / "ATTEMPT.json", dict(root=root["id"], decision=CUT, physics_cap=auth["max_physics"]))
        wrapped = recurrent.CarryReset(mix, original, alternate, verify_state)
        step = session.step

        def with_owner(forced):
            return step(forced=forced, owner=int(wrapped.decision == CUT+1))

        session.step = with_owner
        data = core.episode(session, worker, wrapped, dict(root, fork_decision=CUT), 1.)
        assert charged == session.steps and wrapped.decision > CUT+1
        pack(RUN / "episode.npz", data)
    except BaseException as error:
        capture_partial(RUN / "partial", session, worker, error)
        raise
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close() == os.getpid()


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"])
    guard = make_guard(deadline - 5, audit=audit)
    from g_seed0_pressure import modules

    root = core.read(core.DOC / "center_gap_identity" / "ROOT.json")
    proof = core.read(core.BASE_RUN / "center_gap_identity" / f"{role}_result.json")
    assert root["split"] == "training_only" and root["cap"] == auth["max_physics"] == 42667
    assert auth["identity"] == proof["identity"]
    hold = core.read(core.BASE_RUN / "center_gap_front_carry_hold" / f"{role}_result.json")
    assert hold["held"] == 100 and not hold["collision"] and not hold["boundary"] and not hold["missing"]
    assert hold["cylinder_center_change_m"] > hold["original_cylinder_center_change_m"]
    original = recurrent.read_arrays(core.ROOT / auth["baseline"])
    alternate = recurrent.read_arrays(core.ROOT / auth["early_hold"])
    assert core.score(original)["physics"] == 6436 and core.score(original)["contact"]
    assert core.same(original["states"][:CUT+1], alternate["states"][:CUT+1])
    assert core.same(original["hold_hash"][:CUT], alternate["hold_hash"][:CUT])
    assert not core.same(original["actions"][CUT], alternate["actions"][CUT])
    assert alternate["actions"][CUT].tolist() == hold["alternate_command"]

    _, logic, _, factory = modules()
    keep, adapt, backbone = core.load_models(logic, auth)
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    if audit:
        logic.Native.start = logic.Native.collect = core.forbid
    mix = core.Mixture(logic.L.torch, keep, adapt)
    with patch.object(recurrent, "CUT", CUT):
        if not audit:
            collect(auth, root, proof, original, alternate, logic, factory, mix, guard, deadline)
        path = RUN / "episode.npz"
        saved = recurrent.read_arrays(path)
        for key in ("actions", "states", "hold_hash", "native_counts", "next_poses"):
            assert core.same(saved[key][:CUT+1], alternate[key][:CUT+1])
        assert core.same(saved["states"][CUT+1], alternate["next_states"][CUT])
        assert core.same(saved["fork_integration"], alternate["matched_integration"])
        outcome = core.verify_episode(saved, recurrent.CarryReset(mix, original, alternate),
                                      auth["identity"], dict(root, fork_decision=CUT), 1.)
    if audit:
        adapt.reset_noise()
        adapt.sample = False
        adapt.rng = None
        hidden = None
        with logic.L.torch.no_grad():
            for i, (packet, command) in enumerate(zip(saved["states"], saved["actions"], strict=True)):
                guard()
                if i == CUT:
                    hidden = None
                output, _, hidden, _ = adapt.step(logic.L.torch.from_numpy(packet[None]), hidden)
                assert core.same(output[0].numpy(), command)
    assert not outcome["timeout"] or outcome["physics"] == root["cap"]
    assert 4*outcome["decisions"] <= auth["max_model_calls_main"]
    assert 3*outcome["decisions"] <= auth["max_model_calls_audit"]
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    goal = saved["goal"]
    guard()
    return dict(state="CENTER_GAP_FRONT_CARRY_TERMINAL_MEASURED", decision=CUT, prefix_physics=4300,
                source_terminal=core.score(original), outcome=outcome,
                final_distance_m=float(np.linalg.norm(saved["next_poses"][-1,:2]-goal)),
                minimum_decision_distance_m=float(np.linalg.norm(saved["poses"][:,:2]-goal, axis=1).min()),
                archive_sha256=core.sha(path.read_bytes()), backbone_sha256=backbone,
                intervention_action=saved["actions"][CUT].tolist(), missing=0, qualifying_frozen_families=1,
                native=1, native_commands=4, native_physics_steps=outcome["physics"], optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))

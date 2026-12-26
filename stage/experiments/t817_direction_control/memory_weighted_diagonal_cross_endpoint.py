"""Compare the two frozen endpoints on one preregistered interior crossing."""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_endpoint_qualification as endpoints
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


LABEL = "diagonal_cross_endpoint"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SUPERVISOR = core.supervisor
OPEN_SESSION = core.open_session


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    guard = make_guard(deadline - 5, audit=audit)

    from g_seed0_pressure import modules

    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["fork_decision"] == 0
    assert auth["max_native"] == 2 and auth["max_physics"] == 2 * root["cap"]

    def open_scene(session_type, worker, job, check, charge):
        session = OPEN_SESSION(session_type, worker, job, check, charge)
        try:
            identity = core.inspect_reset(session)
            assert identity["scene_sha256"] == auth["scene_sha256"]
            assert identity["integration_sha256"] not in auth["prior_reset_hashes"]
            assert session.steps == session.env.step_count == session.env.data.time == 0
            assert session.cap == session.env.max_steps == root["cap"] and not session.env._collision()
            return session
        except BaseException:
            session.close()
            raise

    _, logic, _, factory = modules()
    keep, adapt, backbone = core.load_models(logic, auth)
    mix = core.Mixture(logic.L.torch, keep, adapt)
    with patch.object(core, "intended_weight", endpoints.whole_episode_weight), patch.object(endpoints, "RUN", RUN):
        if audit:
            logic.Native.start = logic.Native.collect = core.forbid
        else:
            with patch.object(core, "open_session", open_scene):
                endpoints.collect(logic, factory, dict(roots=[root]), mix, auth, guard, deadline)
        reset, = core.read(RUN / "RESET_CHECKS.json")["resets"]
        assert reset["scene_sha256"] == auth["scene_sha256"] and reset["goal_xy"] == root["goal"]
        assert reset["integration_sha256"] not in auth["prior_reset_hashes"]
        row = endpoints.compare(logic, (keep, adapt), mix, root, reset, audit, guard)
    assert (RUN / "ATTEMPTS.txt").read_text().splitlines() == [f"{root['id']} 0", f"{root['id']} 1"]
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    first, second = row["endpoints"]
    physics = first["physics"] + second["physics"]
    assert 0 < physics <= auth["max_physics"]
    assert all(not ep["timeout"] or ep["physics"] == root["cap"] for ep in (first, second))
    guard()
    return dict(state="FROZEN_DIAGONAL_CROSS_ENDPOINT_COMPLETE", row=row, reset=reset,
                reverse_qualification=second["safe"] and not first["reached"],
                qualifying_families_total=1 + int(row["qualifies_safe_vs_nonarrival"]),
                native=2, native_commands=5, native_physics_steps=physics, optimizer_steps=0,
                missing=0, policies=auth["policies"], backbone_sha256=backbone,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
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

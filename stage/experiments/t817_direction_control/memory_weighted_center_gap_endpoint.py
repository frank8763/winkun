"""Run the frozen Stage endpoints once on the audited center-gap reset."""

import argparse
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as endpoints
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


LABEL = "center_gap_endpoint"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SOURCE = core.DOC / "center_gap_identity"
SUPERVISOR = core.supervisor
OPEN_UNCHANGED = core.open_session


def scene_opener(root, proof):
    import mujoco
    from t881_off_axis_scene_identity_recovery import translate

    sys.path.insert(0, str(core.ROOT / "stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    def open_scene(session_type, worker, job, guard, charge):
        session = OPEN_UNCHANGED(session_type, worker, job, guard, charge)
        try:
            guard()
            assert core.inspect_reset(session) == proof["prior_identity"]
            env = session.env
            geom = env.model.geom(root["cylinder"]).id
            delta = np.asarray(root["cylinder_xy"]) - env.data.geom_xpos[geom, :2]
            native = worker["owner"].E.N.K
            _, position = translate(session, worker["wrapper"], native, delta, mujoco, np, refit_world)
            assert position.tolist() == proof["cylinder_xyz"]
            assert core.inspect_reset(session) == proof["identity"]
            assert session.steps == env.step_count == env.data.time == 0
            assert session.cap == env.max_steps == root["cap"] and not env._collision()
            return session
        except BaseException:
            session.close()
            raise

    return open_scene


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    guard = make_guard(deadline - 5, audit=audit)

    from g_seed0_pressure import modules

    root = core.read(SOURCE / "ROOT.json")
    proof = core.read(core.BASE_RUN / SOURCE.name / "main_result.json")
    assert root["split"] == "training_only" and root["fork_decision"] == 0
    assert proof["task"] == root["id"] and proof["identity"] == auth["reset_identity"]
    assert auth["max_native"] == 2 and auth["max_physics"] == 2 * root["cap"]
    _, logic, _, factory = modules()
    keep, adapt, backbone = core.load_models(logic, auth)
    mix = core.Mixture(logic.L.torch, keep, adapt)
    with patch.object(core, "intended_weight", endpoints.whole_episode_weight), patch.object(endpoints, "RUN", RUN):
        if audit:
            logic.Native.start = logic.Native.collect = core.forbid
        else:
            with patch.object(core, "open_session", scene_opener(root, proof)):
                endpoints.collect(logic, factory, dict(roots=[root]), mix, auth, guard, deadline)
        reset, = core.read(RUN / "RESET_CHECKS.json")["resets"]
        assert reset == dict(proof["identity"], root=root["id"])
        row = endpoints.compare(logic, (keep, adapt), mix, root, reset, audit, guard)
    assert (RUN / "ATTEMPTS.txt").read_text().splitlines() == [f"{root['id']} 0", f"{root['id']} 1"]
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    first, second = row["endpoints"]
    reverse = second["safe"] and not first["reached"]
    physics = first["physics"] + second["physics"]
    assert 0 < physics <= auth["max_physics"]
    assert all(not result["timeout"] or result["physics"] == root["cap"] for result in (first, second))
    guard()
    return dict(state="FROZEN_CENTER_GAP_ENDPOINT_COMPLETE", row=row, reverse_qualification=reverse,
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

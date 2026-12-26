"""Execute one archived-command counterfactual hold at a matched native state."""

import argparse
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_endpoint_qualification as records
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_right_response_state_preflight import baseline


DOC = core.DOC / "right_response_one_hold"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
AT = 19


def read_sources(auth, audit):
    preflight = core.DOC / "right_response_state_preflight"
    assert core.read(preflight / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(preflight / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    plan = core.read(core.BASE_RUN / preflight.name / ("audit_result.json" if audit else "main_result.json"))
    assert plan["decision"] == AT and plan["prefix_physics"] == 1900 and plan["measured_hold_physics"] == 100
    assert not plan["direct_integration_at_decision"]
    path = core.ROOT / auth["original_trace"]
    assert core.sha(path.read_bytes()) == auth["original_trace_sha256"]
    with np.load(path, allow_pickle=False) as data:
        keys = ("states", "actions", "hold_hash", "native_counts", "goal", "poses", "next_poses", "scene")
        archive = {key: data[key][:AT+1] if key not in ("goal", "scene") else data[key] for key in keys}
    assert core.sha(archive["states"].tobytes()) == plan["prefix_packets_sha256"]
    assert core.sha(archive["hold_hash"][:AT].tobytes()) == plan["prefix_hold_digests_sha256"]
    assert core.sha(archive["actions"][:AT].tobytes()) == plan["prefix_actions_sha256"]
    assert core.same(archive["actions"][AT], np.asarray(plan["reference_and_alternate_commands"][0], np.float32))
    return archive, plan


def collect(auth, archive, new_action, guard, deadline):
    from g_seed0_pressure import modules

    root = core.read(core.ROOT / auth["root_path"])
    assert root["split"] == "training_only" and root["id"] == auth["task"]
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    _, logic, _, factory = modules()
    _, session_type, worker = core.setup_native(logic, factory, RUN, deadline)
    total = 0
    alternate_xy = []

    def charge():
        nonlocal total
        total += 1
        assert total <= auth["max_physics"]
        if total > 1900:
            alternate_xy.append(session.env.data.qpos[:2].copy())

    session = None
    try:
        guard()
        session = core.open_session(session_type, worker, job, guard, charge)
        assert core.inspect_reset(session) == auth["identity"] and session.steps == 0
        assert not session.env._collision()
        core.write(RUN / "ATTEMPT.json", dict(root=root["id"], decision=AT, prefix_physics_cap=1900,
                                              new_hold_physics_cap=100, full_episode=False))
        for i in range(AT):
            assert core.same(session.packet(), archive["states"][i])
            row, digest = session.step(forced=archive["actions"][i])
            assert core.same(row[1], archive["actions"][i]) and row[2] == archive["native_counts"][i]
            assert core.same(digest, archive["hold_hash"][i]) and not session.done()
        assert total == session.steps == session.env.step_count == 1900
        assert core.same(session.packet(), archive["states"][AT])
        integration = worker["owner"].E.N.K.R.integration
        state_at_probe = integration(session.env).copy()
        row, _ = session.step(forced=new_action, owner=1)
        assert core.same(row[1], new_action) and 1 <= row[2] <= 100
        assert total == session.steps == 1900 + row[2]
        data = session.arrays(actor_fields=False)
        records.pack(RUN / "local_response.npz", dict(data, matched_integration=state_at_probe,
            hold_hash=np.asarray(session.digests), owner=np.asarray(session.owner, dtype=np.uint8),
            alternate_xy=np.asarray(alternate_xy)))
    except BaseException as error:
        records.capture_partial(RUN / "partial", session, worker, error)
        raise
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close() == os.getpid()


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    guard = make_guard(deadline - 5, audit=True if audit else False)
    archive, plan = read_sources(auth, audit)
    alternate = np.asarray(plan["reference_and_alternate_commands"][1], np.float32)
    assert auth["max_physics"] == 2000 and np.isfinite(alternate).all() and np.abs(alternate).max() <= 1
    assert not core.same(alternate, archive["actions"][AT])
    if not audit:
        collect(auth, archive, alternate, guard, deadline)
    path = RUN / "local_response.npz"
    with np.load(path, allow_pickle=False) as stored:
        raw = dict(stored)
    prefix = slice(None, AT)
    for k in ("states", "actions", "hold_hash", "native_counts", "poses", "next_poses"):
        assert core.same(raw[k][prefix], archive[k][prefix])
    assert core.same(raw["states"][AT], archive["states"][AT]) and raw["owner"].tolist() == [0]*AT+[1]
    assert core.same(raw["actions"][AT], alternate) and core.same(raw["poses"][AT], archive["poses"][AT])
    assert core.sha(raw["initial_native_integration"].tobytes()) == auth["identity"]["integration_sha256"]
    assert raw["matched_integration"].shape == raw["initial_native_integration"].shape
    assert not core.same(raw["matched_integration"], raw["initial_native_integration"])
    assert np.isfinite(raw["matched_integration"]).all() and np.isfinite(raw["final_native_integration"]).all()
    assert not raw["end_flags"][:AT].any()
    collision, arrival, timeout = map(bool, raw["end_flags"][AT])
    total = int(raw["native_counts"].sum())
    physics = int(raw["native_counts"][AT])
    assert 1 <= physics <= 100 and total == 1900 + physics
    assert physics == 100 or collision or arrival or timeout
    assert raw["alternate_xy"].shape == (physics, 2) and np.isfinite(raw["alternate_xy"]).all()
    boundary = bool(np.abs(raw["alternate_xy"]).max() > 7.)
    observed = baseline(raw["poses"][AT], raw["next_poses"][AT], archive["goal"], audit)
    reference = plan["observed_original_response"]
    delta = ({k: round(observed[k] - reference[k], 8) for k in observed} if physics == 100 else None)
    guard()
    return dict(state="RIGHT_RESPONSE_ONE_HOLD_MEASURED", task=auth["task"], decision=AT,
                reference_response=reference, alternate_response=observed, delta=delta,
                reference_command=archive["actions"][AT].tolist(), alternate_command=alternate.tolist(),
                matched_state_sha256=core.sha(raw["matched_integration"].tobytes()),
                file_sha256=core.sha(path.read_bytes()), prefix_physics=1900, alternate_hold_physics=physics,
                collision=collision, arrival=arrival, timeout=timeout, boundary=boundary,
                full_episodes=0, native=1, native_physics_steps=total, native_commands=4, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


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

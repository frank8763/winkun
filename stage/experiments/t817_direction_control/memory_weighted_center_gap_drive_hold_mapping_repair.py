"""Finish the single center-gap alternative with the strict Stage command mapping."""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_center_gap_drive_hold as prior


core = prior.core
DOC = core.DOC / "center_gap_drive_hold_mapping_repair"
RUN = core.BASE_RUN / DOC.name
FAILED = core.BASE_RUN / "center_gap_drive_hold"
SUPERVISOR = core.supervisor


def strict_mapping(command, parameters):
    drive, turn = (float(value) for value in command)
    ratio = .5 * (drive + 1.)
    wheel = ratio * ratio * parameters["max_wheel"]
    steer = turn * parameters["max_steer"]
    speed = parameters["speed_gain"] * wheel
    return [steer, wheel, speed, speed / max(parameters["wheelbase"], .001) * math.tan(steer)]


def half_wheel(command, parameters):
    assert command[0] == 1.
    alternative = np.asarray([math.sqrt(2.)-1., command[1]], dtype=np.float32)
    old, new = (strict_mapping(values, parameters) for values in (command, alternative))
    assert old[1] > 0. and abs(new[1]/old[1] - .5) <= 5e-8
    assert old[0] == new[0]
    return alternative


def failed_prefix(auth):
    failed = core.read(FAILED / "partial.json")
    assert failed["steps"] == 4300 and failed["finished_decisions"] == 43
    assert not (FAILED / "MAPPING.json").exists() and not (FAILED / "response.npz").exists()
    with np.load(FAILED / "partial.npz", allow_pickle=False) as preserved:
        partial = dict(preserved)
    path = core.ROOT / auth["trace"]["path"]
    assert core.sha(path.read_bytes()) == auth["trace"]["sha256"]
    with np.load(path, allow_pickle=False) as original:
        for field in ("states", "actions", "native_counts", "poses", "next_poses", "hold_hash",
                      "end_flags", "history_poses", "history_times", "history_goals"):
            assert core.same(partial[field], original[field][:len(partial[field])])
        assert core.same(partial["actual_packet"], original["states"][43])
        assert core.same(partial["next_states"], original["states"][1:44])
    assert core.same(partial["actual_integration"], partial["final_native_integration"])
    return partial


def solve(auth, audit):
    prefix = failed_prefix(auth)
    base_open = prior.scene_opener
    original = prefix["actual_packet"]

    def qualified_scene(root, proof):
        open_scene = base_open(root, proof)

        def initialize(session_type, worker, job, guard, charge):
            session = open_scene(session_type, worker, job, guard, charge)
            try:
                assert session.steps == 0
                env = session.env
                params = {name: float(getattr(env, name)) for name in prior.PARAMS}
                assert core.sha(original.tobytes()) == auth["packet_sha256"]
                # Check the live map before the physical prefix, using the fixed archived command.
                command = np.asarray(auth["original_command"], np.float32)
                for action in (command, half_wheel(command, params)):
                    np.testing.assert_allclose(env._policy_to_commands(action), strict_mapping(action, params),
                                               atol=1e-12, rtol=0.)
                step = session.step
                integration = worker["owner"].E.N.K.R.integration

                def checked_step(*args, **kwargs):
                    if kwargs.get("owner") == 1:
                        assert core.same(integration(env), prefix["actual_integration"])
                    return step(*args, **kwargs)

                session.step = checked_step
                return session
            except BaseException:
                session.close()
                raise

        return initialize

    with patch.multiple(prior, RUN=RUN, DOC=DOC, mapped=strict_mapping, replacement=half_wheel,
                        scene_opener=qualified_scene):
        result = prior.solve(auth, audit)
    with np.load(RUN / "response.npz", allow_pickle=False) as stored:
        assert core.same(stored["matched_integration"], prefix["actual_integration"])
    assert result["original_mapping"][0] == result["alternate_mapping"][0]
    result.update(state="CENTER_GAP_DRIVE_HOLD_MAPPING_REPAIRED",
                  archived_failed_prefix_physics=4300,
                  combined_physics=4300 + result["native_physics_steps"])
    return result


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

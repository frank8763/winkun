"""Measure the single archived zero-recurrent-state command at a matched state."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_center_gap_drive_hold as prior
from memory_weighted_center_gap_drive_hold_mapping_repair import strict_mapping


core = prior.core
DOC = core.DOC / "center_gap_front_carry_hold"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def solve(auth, audit):
    role = "audit" if audit else "main"
    probe = core.read(core.BASE_RUN / "center_gap_front_carry" / f"{role}_result.json")
    selected, = [row for row in probe["rows"] if row["history_arm"] == 1]
    assert selected["decision"] == 43 and selected["physics"] == 4300 and selected["half_wheel"][1]
    assert selected["zero_carry"][1] == auth["alternate"] and selected["retained"][1] == auth["original_command"]
    original = np.asarray(auth["original_command"], dtype=np.float32)
    alternate = np.asarray(auth["alternate"], dtype=np.float32)
    assert 0. < alternate[0] < original[0] and 0. < alternate[1] < original[1]
    half_result = core.read(core.BASE_RUN / "center_gap_drive_hold_mapping_repair" / f"{role}_result.json")
    assert half_result["held"] == 100 and not half_result["collision"]
    assert half_result["decision"] == selected["decision"]
    anchored = []
    for name, key in (("failed", "actual_integration"), ("half", "matched_integration")):
        path = core.ROOT / auth["anchors"][name]
        with np.load(path, allow_pickle=False) as archive:
            anchored.append(archive[key])
    assert core.same(*anchored)
    before = anchored[0]
    base_open = prior.scene_opener

    def checked_replacement(command, parameters):
        assert core.same(command, original)
        previous, changed = (strict_mapping(action, parameters) for action in (command, alternate))
        assert 0. < changed[1] < .5 * previous[1] and 0. < changed[0] < previous[0]
        return alternate.copy()

    def checked_scene(root, proof):
        open_scene = base_open(root, proof)

        def initialize(session_type, worker, job, guard, charge):
            session = open_scene(session_type, worker, job, guard, charge)
            try:
                env = session.env
                params = {name: float(getattr(env, name)) for name in prior.PARAMS}
                action = checked_replacement(original, params)
                for test in (original, action):
                    np.testing.assert_allclose(env._policy_to_commands(test), strict_mapping(test, params),
                                               atol=1e-12, rtol=0.)
                step = session.step
                integration = worker["owner"].E.N.K.R.integration

                def checked_step(*args, **kwargs):
                    if kwargs.get("owner") == 1:
                        assert core.same(integration(env), before)
                        assert core.same(kwargs["forced"], alternate)
                    return step(*args, **kwargs)

                session.step = checked_step
                return session
            except BaseException:
                session.close()
                raise

        return initialize

    with patch.multiple(prior, RUN=RUN, DOC=DOC, mapped=strict_mapping, replacement=checked_replacement,
                        scene_opener=checked_scene):
        result = prior.solve(auth, audit)
    with np.load(RUN / "response.npz", allow_pickle=False) as stored:
        assert core.same(stored["matched_integration"], before)
    assert result["alternate_command"] == auth["alternate"] and result["held"] <= 100
    result.update(state="CENTER_GAP_FRONT_CARRY_HOLD_MEASURED",
                  anchor_integration_sha256=core.sha(before.tobytes()),
                  archived_half_drive_response=half_result["alternate"],
                  archived_half_drive_mapping=half_result["alternate_mapping"],
                  archived_half_drive_cylinder_center_change_m=half_result["cylinder_center_change_m"])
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

"""Read the complete collision archive in the fixed Stage deviation comparison."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_reentry_deviation as original

runner, core = original.runner, original.core
DOC = runner.DOC.with_name("northeast_reentry_deviation_recovery")
RUN = runner.RUN.with_name(DOC.name)


def inspect_archive(source, guard, audit):
    guard()
    root = core.read(core.ROOT / source["root"])
    account = core.read(core.ROOT / source["account"])
    steps = source["physics"]
    outcome = source["outcome"]
    assert root["id"] == source["id"] and root["split"] == "training_only"
    assert outcome in ("collision", "timeout") and 0 < steps == account["physics"] <= root["cap"]
    if outcome == "timeout":
        assert steps == root["cap"]
    event = account["last_step"]
    assert not (event["domain"] or event["boundary_sides"] or event["contact_disagrees"])
    assert event["step"] == steps and not event["raw_arrival"]
    assert event["raw_collision"] == (outcome == "collision")
    assert event["raw_timeout"] == (outcome == "timeout")
    rows = np.fromfile(core.ROOT / source["telemetry"], dtype="<f8").reshape(-1, 20)
    assert len(rows) == steps and np.isfinite(rows).all() and not rows[:-1, 16:].any()
    assert rows[-1, 16:].tolist() == [float(outcome == "collision"), 0.,
                                     float(outcome == "timeout"), float(outcome == "collision")]
    assert np.array_equal(rows[:, 0], np.arange(1, steps + 1))
    np.testing.assert_allclose(rows[:, 1], .002 * rows[:, 0], rtol=0., atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 5:9], axis=1), 1., rtol=0., atol=1e-8)
    with np.load(core.ROOT / source["commands"], allow_pickle=False) as file:
        actions, starts = file["commands"], file["start_steps"]
        count = len(actions)
        assert count == account["completed_holds"] == account["attempted_holds"]
        assert actions.shape == (count, 2) and np.isfinite(actions).all()
        assert np.array_equal(starts, np.arange(count)*100) and 1 <= steps - starts[-1] <= 100
        result = original.terminal.sample_bands(rows, actions, starts, np.asarray(root["goal"]), audit)
    guard()
    return dict(root=root["id"], branch=source["branch"], outcome=outcome, physics=steps, **result)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.object(original, "RUN", RUN), patch.object(original.terminal, "inspect", inspect_archive):
                result = original.solve(auth, role)
            result["state"] = "STAGE_NORTHEAST_REENTRY_DEVIATION_RECOVERED"
            core.write(RUN/f"{role}_result.json",result)

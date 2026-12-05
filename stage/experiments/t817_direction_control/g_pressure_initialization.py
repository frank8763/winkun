"""Separate actor initialization from the remaining training state for T801 G."""

import argparse
import copy
import json
import os
import time

from g_seed0_pressure import CPU, PRIOR, ROOT, SOURCE, T801, check_resources, modules
from independent_stress_batch import checkpoint, evidence


DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/pressure_evidence_audit"
RUN = ROOT / "stage/runs/t817_direction_control/g_pressure_initialization"
if os.environ.get("STAGE_PRESSURE_SOURCE_LOCK_REPAIR") == "1":
    DOC = DOC / "source_lock_repair"
    RUN = RUN.with_name("g_pressure_initialization_lock_repair")
FRESH = os.environ.get("STAGE_PRESSURE_INITIALIZATION_FRESH") == "1"
if FRESH:
    assert os.environ.get("STAGE_PRESSURE_SOURCE_LOCK_REPAIR") != "1"
    DOC = DOC.with_name("pressure_initialization_followup")
    RUN = RUN.with_name("g_pressure_initialization_followup")


def forbid_native(*args, **kwargs):
    raise RuntimeError("This experiment cannot start or query a native worker")


def solve(audit):
    check_resources()
    isolation = time.monotonic()
    while time.monotonic() - isolation < 30:
        time.sleep(0.5)
        check_resources()
    start = time.monotonic()
    panel, logic, kernel, _ = modules()
    logic.Native.start = logic.Native.step = forbid_native
    learner, p = logic.L, panel.P
    torch, np = learner.torch, logic.np
    project = panel.margin.projection
    auth = p.read(DOC / "AUTHORIZATION.json")
    historical = p.read(ROOT / "stage/runs/t801_preupdate_native_retention/main.json")
    verified = p.read(T801 / "AUDIT.json")
    assert verified["state"] == "PASS_T801_COLD_LOAD_AUDIT"
    previous = p.read(RUN.with_name("g_seed0_pressure") / "main_result.json")
    old_state, actor, _, _, _ = kernel.R.chain(logic)
    recent_state = checkpoint(logic, evidence(p), p)
    old_vector = torch.nn.utils.parameters_to_vector(learner.M.L.variables(actor)).detach()
    common_vector = torch.from_numpy(np.load(SOURCE / "rescue_parameters.npy", allow_pickle=False))
    old_sha = actor.phash()
    assert old_sha == historical["rows"][0]["policy_sha256"]
    assert learner.M.L.fixed_hash(actor) == learner.M.L.fixed_hash(learner.make_actor())
    states = {"t786": old_state, "wprime": recent_state}
    fixed_eval = [
        (PRIOR / "episode_01.npz", p.read(PRIOR / "main_result.json")["rows"][1], 0),
        (PRIOR / "episode_03.npz", p.read(PRIOR / "main_result.json")["rows"][3], 0),
        (ROOT / "stage/runs/t801_preupdate_native_retention/episode_07.npz", historical["rows"][7], 1),
    ]
    histories = []
    for path, row, is_failure in fixed_eval:
        assert row["safe"] == (not is_failure)
        assert p.sha(path.read_bytes()) == row["raw_sha256"]
        item = panel.restore_record(logic, logic.load(path))
        assert item["seed"].tolist() == [-1, -1]
        histories.append((row["stage"] if is_failure else row["task"], item["states"], item["actions"]))
    records = kernel.source_records(logic, 0)
    expected_sources = previous["training"]["source_manifest"]
    assert [row["source_sha256"] for row in records] == [row["sha256"] for row in expected_sources]

    results = {}
    for actor_name, vector in (("t786", old_vector), ("common", common_vector)):
        for train_name, state in states.items():
            check_resources()
            actor, value, adam, value_adam = learner.make()
            panel.margin.copy_vector(torch, learner.M.L.variables(actor), vector)
            initial_sha = actor.phash()
            assert initial_sha == (old_sha if actor_name == "t786" else previous["training"]["initial_policy_sha256"])
            value.load_state_dict(state["value"])
            adam.load_state_dict(copy.deepcopy(state["actor_opt"]))
            value_adam.load_state_dict(copy.deepcopy(state["value_opt"]))
            batches = []
            for _ in range(6):
                check_resources()
                assert time.time() < auth["stop_epoch"]
                batches.append(kernel.update_batch(logic, actor, value, adam, value_adam, records, "G", [0.0, 0.0]))
            policy_sha = actor.phash()
            if (actor_name, train_name) == ("t786", "t786"):
                expected = historical["update_traces"]["seed0_G"]
                assert policy_sha == expected["policy_sha256"]
                assert all(all(actual[k] == row[k] for k in actual)
                           for actual, row in zip(batches, expected["updates"], strict=True))
            if (actor_name, train_name) == ("common", "wprime"):
                expected = previous["training"]
                assert policy_sha == expected["policy_sha256"]
                assert all(all(actual[k] == row[k] for k in actual)
                           for actual, row in zip(batches, expected["batch_trace"], strict=True))
                assert learner.M.digest(learner.checkpoint((actor, value, adam, value_adam))) == expected["checkpoint_state_sha256"]
            metrics = {}
            for name, inputs, logged in histories:
                started = project.single_row_commands(logic, actor, inputs, torch.zeros((len(inputs), 2), dtype=torch.float64))
                delta = (started.double().numpy() - logged).astype(np.float64)
                if name == "G_old_a" and (actor_name, train_name) == ("t786", "t786"):
                    assert not delta.any()
                metrics[name] = dict(rows=len(inputs), rmse=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                                     maximum=np.max(np.abs(delta), axis=0).tolist())
            key = f"{actor_name}__{train_name}"
            results[key] = dict(policy_sha256=policy_sha, initial_policy_sha256=initial_sha,
                                batches=batches, command_metrics=metrics)
            if FRESH and key in ("t786__wprime", "common__t786"):
                final = torch.nn.utils.parameters_to_vector(learner.M.L.variables(actor)).detach().numpy()
                assert final.shape == (11906,) and np.isfinite(final).all()
                path = RUN / f"{key}{'_audit' if audit else ''}.npy"
                with path.open("xb") as handle:
                    np.save(handle, final, allow_pickle=False)
                results[key]["vector_file_sha256"] = p.sha(path.read_bytes())
                if audit:
                    assert path.read_bytes() == (RUN / f"{key}.npy").read_bytes()
    check_resources()
    return dict(state="FOUR_CORNERS_RECONSTRUCTED", results=results, native_physics_steps=0,
                optimizer_steps=408, elapsed_seconds=time.monotonic()-start,
                isolation_sampled_seconds=start-isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    result = solve(args.audit)
    with (RUN / ("audit_result.json" if args.audit else "main_result.json")).open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")

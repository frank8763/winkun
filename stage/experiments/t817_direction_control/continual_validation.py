"""Cold-load the matched continual PPO policies and the common 4/4 reference."""

import hashlib

from preflight import ROOT


RUNS = ROOT / "stage/runs/t817_direction_control"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/continual_two_batches"
TRAINED = RUNS / "continual_two_batches_runtime_repair"
BASELINE = RUNS / "independent_stress_panel"
SOURCE = RUNS / "independent_stress_polished"


def prepare(panel, logic):
    import independent_stress_batch as stress

    p, learner = panel.P, logic.L
    torch = learner.torch
    execution = p.read(DOC / "EXECUTION.json")
    assert execution["state"] == "TWO_BATCHES_QUALIFIED" and execution["model_and_update_audit_pass"]
    assert p.read(DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    report = p.read(TRAINED / "serialization_audit/audit.json")
    assert report["accepted"] == {"ordinary": 8, "protected": 8}
    p_progress = p.read(TRAINED / "serialization_audit/PROGRESS.json")
    assert p_progress["state"] == "INDEPENDENT_FINAL_FILES_MATCH"
    saved = stress.checkpoint(logic, stress.evidence(p), p)

    def reconstruct(path, policy, digest):
        flat = logic.np.load(path, allow_pickle=False)
        assert flat.shape == (11906,) and hashlib.sha256(flat.tobytes()).hexdigest() == digest
        actor = learner.make_actor()
        learner.set_adapters(actor, saved["adapters"])
        panel.margin.copy_vector(torch, tuple(learner.M.L.variables(actor)), torch.from_numpy(flat.copy()))
        actor.requires_grad_(False)
        assert actor.phash() == policy
        return actor

    actors = {
        name: reconstruct(TRAINED / f"{name}_parameters.npy", info["policy_sha256"], info["parameters_sha256"])
        for name, info in report["final"].items()
    }
    for name in actors:
        final_path = TRAINED / f"{name}_parameters.npy"
        assert p.sha(final_path.read_bytes()) == p_progress["final_file_sha256"][final_path.name]
    source = p.read(SOURCE / "main.json")
    assert source["rescue"]["policy_sha256"] == report["starting_policy_sha256"]
    anchor = reconstruct(SOURCE / "rescue_parameters.npy", report["starting_policy_sha256"],
                         source["rescue_parameters_sha256"])
    assert all(learner.M.L.fixed_hash(actor) == learner.M.L.fixed_hash(anchor) for actor in actors.values())
    jobs = panel.contract()
    original_jobs = p.read(BASELINE / "INPUT_CONTRACT.json")
    assert original_jobs == jobs
    raw = p.read(BASELINE / "main_result.json")
    assert p.read(BASELINE / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    reference = raw["rows"][1::2]
    assert [row["task"] for row in reference] == list(panel.TASKS)
    for i, row in enumerate(reference):
        target = BASELINE / f"episode_{2*i+1:02d}.npz"
        assert p.sha(target.read_bytes()) == row["raw_sha256"]
        assert row["arm"] == "rescue" and row["safe"] and row["policy_sha256"] == anchor.phash()
        check = panel.read_episode(logic, anchor, target, row["task"], jobs["tasks"][row["task"]]["job"])
        assert all(row[k] == value for k, value in check.items())
    return actors, jobs, reference, None

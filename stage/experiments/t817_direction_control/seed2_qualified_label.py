"""Load the independently audited, exactly repeated seed-2 training label."""

from preflight import ROOT


DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/seed2_training_fork"
RUN = ROOT / "stage/runs/t817_direction_control/seed2_training_fork_runtime_repair"
HISTORY = "stage/runs/t792_paired_noise_remaining_seeds_final/episode_02.npz"
HISTORY_SHA = "05bc1ad73e8fb68cb2eb468852dffb97b3759e0968ba736a9cedaae8bae9a2e1"


def load(logic, base, original):
    p, np, torch = original.P, logic.np, logic.L.torch
    closed = p.read(DOC / "EXECUTION.json")
    receipt = p.read(DOC / "BACKUP_READBACK_RECEIPT.json")
    assert closed["state"] == "QUALIFIED_TRAINING_FORK" and closed["audit_pass"]
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    report = p.read(RUN / "independent_audit/PARSED_MAIN.json")
    assert report["replay"]["arm"] == "t501_same_history" and report["replay"]["exact"]
    parent = logic.load(p.checked(dict(path=HISTORY, sha256=HISTORY_SHA)))
    rows = closed["trajectory_comparison"]
    a, repeat = [
        p.checked(dict(path=str((RUN / filename).relative_to(ROOT)), sha256=rows[filename]["raw_sha256"]))
        for filename in ("branch_0.npz", "branch_2.npz")
    ]
    assert a.read_bytes() == repeat.read_bytes()
    trial = logic.load(a)
    cut = int(trial["intervention_index"])
    assert cut == 20 and int(trial["intervention_physics"]) == 100
    assert parent["task"].item() == trial["task"].item() == "dev_task6_20"
    assert parent["policy"].item() == trial["policy"].item() == base.phash()
    assert parent["seed"].tolist() == trial["seed"].tolist() == [66920261120, 2]
    for name in ("states", "innovations", "hidden_before"):
        assert logic.same(parent[name][:cut+1], trial[name][:cut+1])
    assert logic.same(parent["actions"][cut], trial["candidate_command"])
    assert logic.same(trial["actions"][cut], trial["simulator_command"])
    assert trial["end_flags"][-1].tolist() == [0, 1, 0]
    assert parent["end_flags"][-1].tolist() == [1, 0, 0]
    states = parent["states"][:25]
    noise = torch.from_numpy(parent["innovations"][:25])
    commands = original.projection.single_row_commands(logic, base, states, noise)
    assert logic.same(commands.numpy(), parent["actions"][:25])
    features = logic.L.M.features(base, {"states": states, "actions": parent["actions"][:25]},
                                   "dev_task6_20", HISTORY_SHA)
    before, target = commands[cut].double(), torch.from_numpy(trial["simulator_command"]).double()
    delta = target - before
    distance = float(delta.norm())
    assert distance > 0 and np.isfinite(distance)
    return features, states, noise, cut, before, target, delta / distance, distance, rows["branch_0.npz"]["raw_sha256"]

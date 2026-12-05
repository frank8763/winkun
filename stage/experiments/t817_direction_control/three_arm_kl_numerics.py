"""Replay the audited rejected KL proposal with a strictly interior solve target."""

import argparse
import fcntl
import json
import os
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
from three_arm_overnight import (
    DOC, ROOT, PRIOR, QUAL_RUN, SHARED_RUN, SHARED_SEEDS, SLOT, isolated, means,
    metric, modules, paths, primitive, project, unchanged_parent,
)


LABEL = "kl-numerics"
PREFLIGHT = "preflight-ready"
FIRST_BLOCK = "s1-b1"
INTERIOR_FACTOR = 0.999999


def solve(audit):
    doc, run = paths(LABEL)
    preflight_doc, preflight_run = paths(PREFLIGHT)
    auth = json.loads((doc/"AUTHORIZATION.json").read_text())
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    assert auth["internal_target_factor"] == INTERIOR_FACTOR
    assert auth["source_trace"] == "K second archived update"
    assert auth["max_projection_proposals_per_role"] == 12
    assert os.sched_getaffinity(0) == {14}
    assert json.loads((preflight_run/"PROGRESS.json").read_text())["state"] == "INDEPENDENT_AUDIT_PASS"
    assert json.loads((preflight_doc/"BACKUP_READBACK_RECEIPT.json").read_text())["state"] == (
        "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED")
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    panel, logic, _, _ = modules()
    import outcome_margin as original

    p, learner = panel.P, logic.L
    torch = learner.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Numerical replay is projection-only")

    logic.Native.start = logic.Native.collect = torch.optim.Adam.step = forbid

    def guard():
        isolated()
        assert time.time() < auth["stop_epoch"]

    contract = p.read(DOC/"DRAFT_CONTRACT.json")
    locked = contract["protection"]
    assert all(auth[key] == value for key, value in locked.items())
    original_cap = locked["kl_mean_limit"]
    vector = torch.nn.utils.parameters_to_vector
    actor, value, _, _ = unchanged_parent(learner, p, logic, original, contract)
    params = tuple(learner.M.L.variables(actor))
    reference_vector = vector(params).detach().clone()
    saved = p.read(preflight_run/"main_result.json")
    trace = saved["traces"]["K"]["actor"]
    assert trace[0]["accepted"] and not trace[1]["accepted"]
    assert saved["first_raw_proposals_equal"]
    history = p.checked(dict(path=str(PRIOR/"episode_03.npz"), sha256=contract["inputs"]["anchor_record_sha256"]))
    old = panel.restore_record(logic, logic.load(history))
    reference = means(learner, actor, old["states"])
    assert np.array_equal(reference, old["locations"])
    features = learner.M.features(actor, old, contract["inputs"]["anchor_task"], contract["inputs"]["anchor_record_sha256"])
    anchor = (old["states"], features, reference, old["actions"].astype(np.float64))

    new = contract["evaluation"]["order"][-1]
    job = p.read(QUAL_RUN/"INPUT_CONTRACT.json")["tasks"][new]["job"]

    def archived_groups(data_path, result_path, records, seeds):
        rows, data = [], []
        for index, seed in enumerate(seeds):
            guard()
            saved_row = records[index]
            path = p.checked(dict(path=str(data_path/f"episode_{index:02d}.npz"), sha256=saved_row["raw_sha256"]))
            row = panel.read_episode(logic, actor, path, new, job, record_slot=SLOT, policy_seed=seed)
            assert all(saved_row[key] == item for key, item in row.items())
            rows.append(row)
            data.append(panel.restore_record(logic, logic.load(path)))
        computed = panel.E.common_batch(learner, actor, value, data, rows)
        observed = torch.cat([group[-1] for group in computed]).detach()
        advantage = torch.from_numpy(np.load(result_path/"K_advantages_01.npy", allow_pickle=False))
        assert torch.allclose(observed, advantage, atol=1e-12, rtol=1e-12)
        lengths = [group[-1].numel() for group in computed]
        return [(*group[:-1], a) for group, a in zip(computed, advantage.split(lengths), strict=True)]

    groups = archived_groups(SHARED_RUN, preflight_run, saved["rows"], SHARED_SEEDS)
    before = torch.from_numpy(np.load(preflight_run/"K_actor_accepted_01.npy", allow_pickle=False))
    proposal = torch.from_numpy(np.load(preflight_run/"K_actor_proposal_02.npy", allow_pickle=False))
    assert before.shape == proposal.shape == reference_vector.shape
    assert p.sha(proposal.numpy().tobytes()) == trace[1]["raw_proposal_vector_sha256"]
    original.copy_vector(torch, params, before)
    assert actor.phash() == trace[0]["policy_sha256"]
    previous = metric(logic, original, actor, groups, anchor[0], anchor[2])
    original.copy_vector(torch, params, proposal)
    raw = metric(logic, original, actor, groups, anchor[0], anchor[2])
    assert raw == {key: trace[1]["proposal"][key] for key in raw}
    floor = max(previous["ppo"], raw["ppo"])

    def replay(inner_cap):
        guard()
        original.copy_vector(torch, params, proposal)
        inner_accepted, iterations = project(logic, original, actor, params, proposal, groups,
            anchor, floor, "K", dict(locked, kl_mean_limit=inner_cap), guard)
        measured = metric(logic, original, actor, groups, anchor[0], anchor[2])
        correction = float((vector(params).detach()-proposal).norm())
        outer_accept = (measured["kl_mean"] <= original_cap and measured["ppo"] >= floor
                        and correction <= locked["shared_projection_radius"])
        return dict(inner_cap=inner_cap, inner_accept=inner_accepted, original_contract_pass=outer_accept,
                    iterations=iterations, measured=measured, correction_norm=correction,
                    original_kl_slack=original_cap-measured["kl_mean"], ppo_floor_slack=measured["ppo"]-floor)

    reproduced = replay(original_cap)
    assert not reproduced["original_contract_pass"]
    assert len(reproduced["iterations"]) == len(trace[1]["iterations"]) == 7
    for new_iteration, saved_iteration in zip(reproduced["iterations"], trace[1]["iterations"], strict=True):
        for key in ("accepted", "kl_mean", "ppo", "max_executed_delta", "correction_norm"):
            assert new_iteration[key] == saved_iteration[key], key
    interior = replay(original_cap*INTERIOR_FACTOR)
    candidate = vector(params).detach().numpy().copy()
    candidate_hash = actor.phash()
    candidate_path = run/"interior_candidate.npy"
    if audit:
        assert np.array_equal(candidate, np.load(candidate_path, allow_pickle=False))
    else:
        with candidate_path.open("xb") as stream:
            np.save(stream, candidate, allow_pickle=False)

    first_doc, first_run = paths(FIRST_BLOCK)
    assert p.read(first_run/"PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(first_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == (
        "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED")
    first = p.read(first_run/"main_result.json")
    k, c = (first["traces"][arm]["actor"] for arm in ("K", "C"))
    assert all(k[0][key] == c[0][key] for key in ("policy_sha256", "adam_sha256"))
    assert all(k[1][key] == c[1][key] for key in (
        "clipped_grad_sha256", "raw_adam_state_sha256", "raw_proposal_vector_sha256"))
    assert not k[1]["accepted"] and c[1]["accepted"]
    assert job == p.read(first_run/"INPUT_CONTRACT.json")["tasks"][new]["job"]
    original.copy_vector(torch, params, reference_vector)
    assert actor.phash() == contract["inputs"]["reference_actor_sha256"]
    first_seeds = p.read(first_doc/"AUTHORIZATION.json")["seeds"]
    first_groups = archived_groups(first_run, first_run, first["rows"], first_seeds)

    def evaluate_saved(file):
        vector_cpu = torch.from_numpy(np.load(first_run/file, allow_pickle=False))
        original.copy_vector(torch, params, vector_cpu)
        return vector_cpu, metric(logic, original, actor, first_groups, anchor[0], anchor[2])

    _, first_before = evaluate_saved("K_actor_accepted_01.npy")
    assert actor.phash() == k[0]["policy_sha256"]
    first_raw_vector, first_raw = evaluate_saved("K_actor_proposal_02.npy")
    assert p.sha(first_raw_vector.numpy().tobytes()) == k[1]["raw_proposal_vector_sha256"]
    first_c_vector, first_c = evaluate_saved("C_actor_accepted_02.npy")
    assert actor.phash() == c[1]["policy_sha256"]
    first_floor = max(first_before["ppo"], first_raw["ppo"])
    first_correction = float((first_c_vector-first_raw_vector).norm())
    first_witness = dict(measured=first_c, ppo_floor=first_floor, correction_norm=first_correction,
                         k_last_kl_overshoot=k[1]["iterations"][-1]["kl_mean"]-original_cap,
                         c_feasible_under_k=(first_c["kl_mean"] <= original_cap and first_c["ppo"] >= first_floor
                             and first_correction <= locked["shared_projection_radius"]),
                         same_pre_update_policy_adam_and_second_raw_proposal=True)
    assert first_witness["c_feasible_under_k"]
    guard()
    return dict(state="ORIGINAL_GATE_RECOVERED" if interior["original_contract_pass"] else "ORIGINAL_GATE_STILL_REJECTS",
                original=reproduced, interior=interior, first_prospective_shared_block_witness=first_witness,
                candidate_policy_sha256=candidate_hash,
                candidate_vector_sha256=p.sha(candidate.tobytes()), original_cap=original_cap, ppo_floor=floor,
                duration_contract=dict(native=0, physics=0, commands=0),
                native_physics_steps=0, optimizer_steps=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolation)


def after_cohort():
    from three_arm_driver import ENV, NIGHT, activity, call, closeout, git_publish, sync

    doc, run = paths(LABEL)
    preflight_doc, preflight_run = paths(PREFLIGHT)
    root = sync.read(NIGHT/"NIGHT_AUTHORIZATION.json")
    with (run.parent/"night_driver.lock").open("a+b") as driver:
        fcntl.flock(driver, fcntl.LOCK_EX)
        cohort = sync.read(NIGHT/"FIXED_COHORT_EXIT.json")
        assert FIRST_BLOCK in cohort["completed"]
        assert time.time()+900 < root["science_stop"]
        own = 2*2**20
        used = int(call(["du", "-sb", str(run.parent)], root["all_stop"]).split()[0])
        assert used+own <= root["max_reserved_bytes"]
        entry = ROOT / __file__
        now = time.time()
        unit = "stage-t817-three-arm-kl-numerics.service"
        locked = sync.read(DOC/"DRAFT_CONTRACT.json")["protection"]
        inputs = dict(root["fixed_inputs_sha256"])
        first_doc, first_run = paths(FIRST_BLOCK)
        paths_to_lock = [entry, NIGHT/"NEXT_AFTER_COHORT.md", NIGHT/"FOLLOWUP_PRIMARY_REVIEW.md",
            NIGHT/"FIXED_COHORT_EXIT.json", preflight_doc/"BACKUP_READBACK_RECEIPT.json",
            first_doc/"AUTHORIZATION.json", first_doc/"BACKUP_READBACK_RECEIPT.json",
            *[preflight_run/name for name in ("main_result.json", "PROGRESS.json", "K_advantages_01.npy",
                "K_actor_accepted_01.npy", "K_actor_proposal_02.npy")],
            *[first_run/name for name in ("main_result.json", "PROGRESS.json", "INPUT_CONTRACT.json",
                "K_advantages_01.npy", "K_actor_accepted_01.npy", "K_actor_proposal_02.npy", "C_actor_accepted_02.npy",
                "episode_00.npz", "episode_01.npz", "episode_02.npz", "episode_03.npz")]]
        inputs.update({str(path.relative_to(ROOT)): sync.file_sha(path) for path in paths_to_lock})
        auth = dict(locked, state="REGISTERED_READ_ONLY_KL_NUMERICAL_REPLAY", unit=unit,
            internal_target_factor=INTERIOR_FACTOR, source_trace="K second archived update",
            max_projection_proposals_per_role=12, seeds=list(SHARED_SEEDS), preflight=False,
            max_native=0, max_physics=0, max_commands=0, max_optimizer_steps=0, run_bytes_max=own,
            max_file_bytes=768*1024, main_limit_s=45, audit_limit_s=45, transport_limit_s=180,
            result_files=dict(main="main_result.json", audit="audit_result.json"),
            start_epoch=now, scout_wait_stop_epoch=now+480, stop_epoch=now+680, outer_stop=now+895,
            inputs_sha256=inputs)
        doc.mkdir(exist_ok=True)
        auth_file = doc/"AUTHORIZATION.json"
        if auth_file.exists():
            auth = sync.read(auth_file)
        else:
            with auth_file.open("x") as stream:
                json.dump(auth, stream, indent=2, allow_nan=False)
                stream.write("\n")
        intent = doc/"LAUNCH_INTENT.json"
        if not intent.exists() and not run.exists():
            git_publish([auth_file], "Lock the zero-physics KL convergence follow-up", auth["scout_wait_stop_epoch"])
            assert activity(unit, auth["outer_stop"])["MainPID"] == "0"
            remaining = int(auth["stop_epoch"]-time.time())
            assert remaining > 220
            with intent.open("x") as stream:
                json.dump(dict(unit=unit, epoch=time.time()), stream)
            call(["systemd-run", "--user", f"--unit={unit}", "-p", f"WorkingDirectory={ROOT}",
                  "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                  "-p", "AllowedCPUs=14", "-p", "Nice=19", "-p", f"RuntimeMaxSec={remaining}",
                  "/usr/bin/env", *ENV, "taskset", "-c", "14", sys.executable, str(entry), "--supervise"],
                 auth["outer_stop"], limit=15)
        assert closeout(LABEL, root, auth), "Numerical replay audit did not pass"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--supervise", action="store_true")
    parser.add_argument("--after-cohort", action="store_true")
    args = parser.parse_args()
    doc, run = paths(LABEL)
    if args.after_cohort:
        assert not (args.audit or args.supervise)
        after_cohort()
    elif args.supervise:
        assert not args.audit
        auth = json.loads((doc/"AUTHORIZATION.json").read_text())
        supervisor.DOC, supervisor.RUN = doc, run
        supervisor.ENTRY = ROOT / __file__
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(args.audit)
        with (run/("audit_result.json" if args.audit else "main_result.json")).open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False, default=primitive)
            stream.write("\n")

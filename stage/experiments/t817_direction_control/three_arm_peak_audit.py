"""Compare latent, clipped and executed peak gates on frozen T817 proposals."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
from three_arm_driver import ENV, NIGHT, activity, call, closeout, git_publish, sync
from three_arm_overnight import ARMS, DOC, PRIOR, ROOT, isolated, means, measure, modules, paths, unchanged_parent


LABEL = "peak-gate-audit"
RECOVERY_LABEL = "peak-gate-isolation-recovery"
ENTRY = Path(__file__).resolve()
BLOCKS = tuple(f"s{seed}-b{block}" for seed in range(1, 4) for block in range(1, 4))
KINDS = ("proposal", "accepted")
STEPS = range(1, 5)
VECTOR_COUNT = len(BLOCKS)*len(ARMS)*len(KINDS)*len(STEPS)


def vectors(run):
    for arm in ARMS:
        for step in STEPS:
            for kind in KINDS:
                yield arm, step, kind, run/f"{arm}_actor_{kind}_{step:02d}.npy"


def solve():
    doc, run = paths(LABEL)
    auth = sync.read(doc/"AUTHORIZATION.json")
    assert auth["blocks"] == list(BLOCKS) and auth["vectors_per_role"] == VECTOR_COUNT
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    assert os.sched_getaffinity(0) == {14}
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    panel, logic, _, _ = modules()
    import outcome_margin as original

    p, learner = panel.P, logic.L
    torch = learner.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Peak gate audit permits only saved-input policy inference")

    logic.Native.start = logic.Native.collect = torch.optim.Adam.step = forbid
    torch.autograd.grad = torch.Tensor.backward = forbid
    contract = p.read(DOC/"DRAFT_CONTRACT.json")
    limit = contract["protection"]["executed_max_limit"]
    assert auth["command_peak_limit"] == limit
    actor, _, _, _ = unchanged_parent(learner, p, logic, original, contract)
    params = tuple(learner.M.L.variables(actor))
    path = p.checked(dict(path=str(PRIOR/"episode_03.npz"), sha256=contract["inputs"]["anchor_record_sha256"]))
    old = panel.restore_record(logic, logic.load(path))
    reference = means(learner, actor, old["states"])
    reference_clipped = reference.clip(-1, 1)
    reference_executed = reference_clipped.astype(np.float32).astype(np.float64)
    assert np.array_equal(reference, old["locations"])
    assert np.array_equal(reference_executed, old["actions"])
    assert len(reference) == auth["anchor_rows"]
    rows = []
    for label in BLOCKS:
        prior_doc, prior_run = paths(label)
        main = p.read(prior_run/"main_result.json")
        for arm, step, kind, file in vectors(prior_run):
            try:
                isolated()
            except RuntimeError as exc:
                if str(exc) != "Other research line overlaps Stage physical cores":
                    raise
                supervisor.wait_for_clear_cores(auth["stop_epoch"])
                isolated()
            assert time.time() < auth["stop_epoch"]
            saved = main["traces"][arm]["actor"][step-1]
            data = np.load(file, allow_pickle=False)
            if kind == "proposal":
                assert p.sha(data.tobytes()) == saved["raw_proposal_vector_sha256"]
            original.copy_vector(torch, params, torch.from_numpy(data))
            if kind == "accepted":
                assert actor.phash() == saved["policy_sha256"]
            current = means(learner, actor, old["states"])
            exact = measure(reference, current)
            expected = saved["proposal"] if kind == "proposal" else saved["final"]
            assert all(exact[key] == expected[key] for key in exact)
            clipped = current.clip(-1, 1)
            diffs = {"latent": np.abs(current-reference),
                     "clipped_float64": np.abs(clipped-reference_clipped),
                     "executed_float32": np.abs(clipped.astype(np.float32).astype(np.float64)-reference_executed)}
            peaks = {key: float(delta.max()) for key,delta in diffs.items()}
            passes = {key: peak <= limit for key,peak in peaks.items()}
            assert not passes["latent"] or passes["clipped_float64"]
            witness = {}
            if len(set(passes.values())) > 1:
                for key,delta in diffs.items():
                    row, coord = np.unravel_index(delta.argmax(), delta.shape)
                    witness[key] = dict(row=int(row), coordinate=int(coord),
                        latent_reference=float(reference[row,coord]), latent_candidate=float(current[row,coord]))
            rows.append(dict(block=label, arm=arm, step=step, kind=kind,
                vector_sha256=p.sha(data.tobytes()), peak=peaks, passes=passes,
                saturated_coordinates=int((np.abs(current)>1.).sum()), witness=witness))
    assert len(rows) == VECTOR_COUNT
    clip_only = sum(row["passes"]["latent"] != row["passes"]["clipped_float64"] for row in rows)
    precision_only = sum(row["passes"]["clipped_float64"] != row["passes"]["executed_float32"] for row in rows)
    unique = len({row["vector_sha256"] for row in rows})
    return dict(state="ARCHIVED_PEAK_GATES_COMPARED", rows=rows, vectors=len(rows), unique_vectors=unique,
                clipping_changes_gate=clip_only, float32_changes_gate=precision_only,
                either_changes_gate=sum(row["passes"]["latent"] != row["passes"]["executed_float32"] for row in rows),
                anchor_rows=len(reference), reference_saturated_coordinates=int((np.abs(reference)>1.).sum()),
                duration_contract=dict(native=0, physics=0, commands=0), native_physics_steps=0,
                optimizer_steps=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolation)


def register_and_launch():
    doc, run = paths(LABEL)
    root = sync.read(NIGHT/"NIGHT_AUTHORIZATION.json")
    with (run.parent/"night_driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cohort = sync.read(NIGHT/"FIXED_COHORT_EXIT.json")
        assert cohort["completed"] == list(BLOCKS) and not cohort["missing"]
        assert activity("stage-t817-three-arm-post-cohort.service", root["all_stop"])["MainPID"] == "0"
        assert sync.read(paths("kl-numerics")[0]/"EXECUTION.json")["audit_pass"]
        assert sync.read(paths("kl-numerics")[0]/"BACKUP_READBACK_RECEIPT.json")["state"] == (
            "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED")
        now = time.time()
        assert now+1100 < root["science_stop"]
        own = 2*2**20
        used = int(call(["du","-sb",str(run.parent)],root["all_stop"]).split()[0])
        assert used+own <= root["max_reserved_bytes"]
        locked = sync.read(DOC/"DRAFT_CONTRACT.json")
        initial = [ENTRY, NIGHT/"PEAK_AUDIT_PROTOCOL.md", NIGHT/"FIXED_COHORT_EXIT.json",
                   paths("kl-numerics")[0]/"BACKUP_READBACK_RECEIPT.json"]
        inputs = dict(root["fixed_inputs_sha256"])
        inputs.update({str(path.relative_to(ROOT)):sync.file_sha(path) for path in initial})
        for label in BLOCKS:
            prior_doc, prior_run = paths(label)
            assert sync.read(prior_doc/"EXECUTION.json")["audit_pass"]
            assert sync.read(prior_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == (
                "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED")
            backup = {row["path"]:row["sha256"] for row in sync.read(prior_doc/"RESTORE_INDEX.json")["members"]}
            files = [prior_run/"main_result.json", *[item[-1] for item in vectors(prior_run)]]
            for path in files:
                relative = str(path.relative_to(ROOT))
                sha = sync.file_sha(path)
                assert sha == backup[relative]
                inputs[relative] = sha
        unit = f"stage-t817-three-arm-{LABEL}.service"
        auth = dict(state="REGISTERED_ARCHIVED_PEAK_GATE_AUDIT", unit=unit, preflight=False, seeds=[],
            blocks=list(BLOCKS), vectors_per_role=VECTOR_COUNT, anchor_rows=locked["inputs"]["anchor_rows"],
            command_peak_limit=locked["protection"]["executed_max_limit"],
            max_native=0, max_physics=0, max_commands=0, max_optimizer_steps=0, run_bytes_max=own,
            max_file_bytes=768*1024, main_limit_s=120, audit_limit_s=120, transport_limit_s=180,
            result_files=dict(main="main_result.json", audit="audit_result.json"),
            start_epoch=now, scout_wait_stop_epoch=now+480, stop_epoch=now+825, outer_stop=now+1085,
            inputs_sha256=inputs)
        if LABEL == RECOVERY_LABEL:
            original_doc, original_run = paths("peak-gate-audit")
            previous = sync.read(original_doc/"AUTHORIZATION.json")
            evidence = sync.read(original_doc/"EXECUTION.json")
            assert not evidence["audit_pass"] and not (original_run/"main_result.json").exists()
            assert "overlaps Stage physical cores" in (original_run/"main.stderr").read_text()
            assert (original_doc/"REMOTE_HEAD.json").exists()
            auth.update(state="REGISTERED_ISOLATION_RECOVERY_WITHIN_ORIGINAL_DEADLINE",
                        main_limit_s=80, audit_limit_s=80,
                        scout_wait_stop_epoch=min(now+95, previous["stop_epoch"]-270),
                        stop_epoch=previous["stop_epoch"], outer_stop=previous["outer_stop"])
            assert auth["stop_epoch"]-now > 280
            for path in (original_doc/"AUTHORIZATION.json", original_doc/"REMOTE_HEAD.json", original_run/"main.stderr"):
                inputs[str(path.relative_to(ROOT))] = sync.file_sha(path)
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
            git_publish([auth_file], "Lock the archived latent and executed command peak comparison",
                        auth["scout_wait_stop_epoch"])
            assert activity(unit, auth["outer_stop"])["MainPID"] == "0"
            remaining = int(auth["stop_epoch"]-time.time())
            assert remaining > auth["main_limit_s"]+auth["audit_limit_s"]+105
            with intent.open("x") as stream:
                json.dump(dict(unit=unit, epoch=time.time()), stream)
            call(["systemd-run", "--user", f"--unit={unit}", "-p", f"WorkingDirectory={ROOT}",
                  "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                  "-p", "AllowedCPUs=14", "-p", "Nice=19", "-p", f"RuntimeMaxSec={remaining}",
                  "/usr/bin/env", *ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise",
                  *(["--isolation-recovery"] if LABEL == RECOVERY_LABEL else [])],
                 auth["outer_stop"], limit=15)
        assert closeout(LABEL, root, auth), "Archived peak gate audit did not pass"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--launch", action="store_true")
    parser.add_argument("--isolation-recovery", action="store_true")
    args = parser.parse_args()
    if args.isolation_recovery:
        LABEL = RECOVERY_LABEL
    doc, run = paths(LABEL)
    if args.launch:
        register_and_launch()
    elif args.supervise:
        auth = sync.read(doc/"AUTHORIZATION.json")
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        if args.isolation_recovery:
            supervisor.ENTRY_ARGS = ("--isolation-recovery",)
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve()
        with (run/("audit_result.json" if args.audit else "main_result.json")).open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")

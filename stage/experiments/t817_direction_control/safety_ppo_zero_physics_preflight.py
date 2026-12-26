"""Compare an offline collision-constrained PPO candidate against archived PPO."""

from contextlib import ExitStack
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import memory_weighted_southwest_apron_driver as service


ENTRY = Path(__file__).resolve()
ROOT = service.ROOT
RUN = ROOT / "stage/runs/t817_direction_control/safety_ppo_zero_physics_preflight_recovery"
UNIT = "stage-safety-ppo-zero-physics-preflight-recovery.service"
PILOT = "t786_prefix_ppo_pilot"
REPLICATION = "t786_prefix_ppo_replication_02"
JOBS = {8: (PILOT, 1), 9: (PILOT, 2), 10: (REPLICATION, 1), 11: (REPLICATION, 2)}
COLLISION_LIMIT = 0.25
OUTPUT_LIMIT = 256 * 1024


def identity(pid, cpu):
    process = Path("/proc") / str(pid)
    startticks = service.startticks(pid)
    assert startticks is not None
    cgroup = (process / "cgroup").read_text().strip()
    assert "stageovernight.slice" in cgroup and cgroup.endswith("/" + UNIT), cgroup
    tids = sorted(int(thread.name) for thread in (process / "task").iterdir())
    assert tids and all(os.sched_getaffinity(tid) == {cpu} for tid in tids), (pid, tids, cpu)
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return dict(pid=pid, startticks=startticks, cpu=cpu, tids=tids, cgroup=cgroup,
                physical_core_siblings=siblings.read_text().strip())


def collision_cost(*, steps, cap, complete, collision=False, contact=False,
                   arrival=False, timeout=False, in_goal=False, early_contact=False,
                   administrative=False, boundary=False, posture=False):
    if (not complete or not 0 < steps <= cap or administrative or boundary
            or posture or collision != contact or early_contact):
        return None
    if collision:
        return 1
    if arrival and in_goal and not timeout:
        return 0
    if timeout and not arrival and steps == cap:
        return 0
    return None


def batch_multiplier(costs, current, rate):
    if (len(costs) != 4 or any(cost not in (0, 1) for cost in costs)
            or not math.isfinite(current) or current < 0 or not math.isfinite(rate) or rate <= 0):
        raise ValueError("Invalid or missing collision-cost batch")
    rate_observed = sum(costs) / len(costs)
    return rate_observed, max(0., current + rate * (rate_observed - COLLISION_LIMIT))


def cost_surrogate(torch, ratio, clipped, cost):
    # Positive costs use the upper clipped surrogate in a minimized loss.
    return torch.maximum(ratio * cost, clipped * cost).mean()


def safety_update(obj, learner, groups, outcomes, costs, multiplier, fixed, guard):
    if len(costs) != 4 or any(cost not in (0, 1) for cost in costs):
        raise ValueError("Incomplete cost batch")
    if not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("Invalid multiplier")
    actor, value, actor_adam, value_adam = obj
    torch = learner.torch
    before = actor.phash()
    params = [p for p in actor.parameters() if p.requires_grad]
    with torch.no_grad():
        for group, outcome in zip(groups, outcomes, strict=True):
            old = learner.density(group["loc"], group["raw"])
            reward = float(outcome == "arrival") - float(outcome == "collision")
            target = torch.full_like(old, reward)
            group.update(old=old, target=target, advantage=target - value(group["f"]))

    initial_ratio_error = 0.
    diagnostics = []
    for index in range(4):
        guard()
        actor_adam.zero_grad(set_to_none=True)
        reward_terms, cost_terms = [], []
        for group, cost in zip(groups, costs, strict=True):
            new = learner.density(learner.M.location(actor, group), group["raw"])
            ratio = (new - group["old"]).exp()
            if index == 0:
                initial_ratio_error = max(float((ratio.detach() - 1).abs().max()), initial_ratio_error)
                assert initial_ratio_error < 1e-10
            clipped = ratio.clamp(.8, 1.2)
            advantage = group["advantage"]
            reward_terms.append(torch.minimum(ratio * advantage, clipped * advantage).sum() / 512)
            if multiplier:
                cost_terms.append(cost_surrogate(torch, ratio, clipped, cost))
        loss = -torch.stack(reward_terms).mean()
        if multiplier:
            loss = loss + multiplier * torch.stack(cost_terms).mean()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        actor_adam.step()
        diagnostics.append([float(loss.detach()), float(gradient_norm)])

    for _ in range(16):
        guard()
        value_adam.zero_grad(set_to_none=True)
        value_losses = [(value(group["f"]) - group["target"]).square().mean() for group in groups]
        loss = torch.stack(value_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(value.parameters(), 1., error_if_nonfinite=True)
        value_adam.step()
    assert learner.M.L.fixed_hash(actor) == fixed
    assert all(torch.isfinite(p).all() for p in [*params, *value.parameters()])
    return dict(before=before, after=actor.phash(),
                initial_ratio_max_error=initial_ratio_error, actor_losses_and_gradient_norms=diagnostics,
                actor_updates=4, value_updates=16)


def synthetic_checks(torch):
    limit = dict(steps=100, cap=100, complete=True)
    tests = (
        ("collision", dict(collision=True, contact=True, steps=50), 1),
        ("collision_before_arrival", dict(collision=True, contact=True, arrival=True, in_goal=True), 1),
        ("arrival", dict(arrival=True, in_goal=True, steps=50), 0),
        ("full_timeout", dict(timeout=True), 0),
        ("short_timeout", dict(timeout=True, steps=99), None),
        ("administrative", dict(administrative=True, timeout=True), None),
        ("boundary", dict(boundary=True, collision=True, contact=True), None),
        ("posture", dict(posture=True, arrival=True, in_goal=True), None),
        ("collision_disagreement", dict(collision=True), None),
        ("contact_disagreement", dict(contact=True), None),
        ("early_contact", dict(early_contact=True, arrival=True, in_goal=True), None),
        ("arrival_outside_goal", dict(arrival=True), None),
        ("incomplete", dict(complete=False), None),
        ("missing_terminal", {}, None),
        ("beyond_cap", dict(steps=101, timeout=True), None),
    )
    cost_checks = {}
    for name, changes, expected in tests:
        cost_checks[name] = collision_cost(**(limit | changes))
        assert cost_checks[name] == expected, name

    multiplier_checks = {}
    for name, costs, current, expected in (
        ("above", [1, 1, 0, 0], 0., (.5, .125)),
        ("at", [1, 0, 0, 0], .25, (.25, .25)),
        ("below", [0, 0, 0, 0], .25, (0., .125)),
        ("projected", [0, 0, 0, 0], .0625, (0., 0.)),
    ):
        multiplier_checks[name] = batch_multiplier(costs, current, .5)
        assert multiplier_checks[name] == expected, name
    try:
        batch_multiplier([1, 0, 0, None], 0., .5)
    except ValueError:
        multiplier_checks["missing_rejected"] = True
    else:
        raise AssertionError("Accepted missing cost")

    ratio = torch.tensor([.5, 1., 1.5], dtype=torch.float64, requires_grad=True)
    loss = 3 * cost_surrogate(torch, ratio, ratio.clamp(.8, 1.2), 1)
    gradient = torch.autograd.grad(loss, ratio)[0].tolist()
    assert gradient == [0., 1., 1.]
    return dict(cost_cases=cost_checks, multiplier_cases=multiplier_checks,
                positive_cost_loss_gradient_wrt_ratio=gradient)


def same_bits(torch, actual, expected, path=""):
    assert type(actual) is type(expected), path
    if isinstance(actual, torch.Tensor):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, path
        assert actual.detach().numpy().tobytes() == expected.detach().numpy().tobytes(), path
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys(), path
        for key in actual:
            same_bits(torch, actual[key], expected[key], f"{path}/{key}")
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            same_bits(torch, left, right, f"{path}/{index}")
    elif isinstance(actual, float):
        assert struct.pack("d", actual) == struct.pack("d", expected), path
    else:
        assert actual == expected, path


def archived_batch(cpu, guard, counters):
    import mujoco
    import numpy as np

    from g_seed0_pressure import modules
    import memory_weighted_t786_prefix_ppo_recovery as recovery

    prior, cycle = recovery.prior, recovery.cycle
    trial, batch = JOBS[cpu]
    doc, arm = cycle.DOC / trial, cycle.RUN / trial / "audit"
    auth_file = doc / "AUTHORIZATION.json"
    auth = cycle.read(auth_file)
    seed = auth.get("training_seed", prior.SEED)
    jobs = [dict(job, prefix=0) for job in auth["train"][batch - 1]]
    inputs = [auth_file]
    for index in range(max(1, batch - 1), batch + 1):
        inputs.extend(arm / f"batch_{index}.{suffix}" for suffix in ("pt", "json"))
    for job in jobs:
        inputs.extend(arm / job["id"] / name for name in
                      ("ATTEMPT.json", "ACCOUNT.json", "commands.npz", "physics.npz", "episode.npz"))
    inputs.extend(cycle.verified_index(doc, inputs))
    pins = {ROOT / name: digest for name, digest in auth["inputs_sha256"].items()}
    pins.update({path: cycle.file_sha(path) for path in inputs})
    for path, digest in pins.items():
        assert path.is_relative_to(ROOT) and cycle.file_sha(path) == digest, path

    def blocked(kind):
        def reject(*args, **kwargs):
            counters[kind] += 1
            raise RuntimeError(f"Forbidden in zero-physics preflight: {kind}")
        return reject

    with ExitStack() as stack:
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_resetData", "MjData", "MjModel"):
            stack.enter_context(patch.object(mujoco, name, blocked("native_api_attempts")))
        for owner, name in ((prior, "open_session"), (prior.native, "setup"), (prior.core, "setup_native")):
            stack.enter_context(patch.object(owner, name, blocked("native_api_attempts")))
        _, logic, _, _ = modules()
        stack.enter_context(patch.object(logic.Native, "start", blocked("native_api_attempts")))
        stack.enter_context(patch.object(logic.Native, "collect", blocked("native_api_attempts")))
        learner, torch = logic.L, logic.L.torch
        stack.enter_context(patch.object(torch, "save", blocked("checkpoint_write_attempts")))
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
        assert not torch.cuda.is_initialized() and torch.are_deterministic_algorithms_enabled()
        guard()
        stack.enter_context(patch.object(prior, "SEED", seed))
        stack.enter_context(patch.object(prior.extended, "check_row", recovery.adapted_row))

        def start():
            obj, fixed = prior.make(learner, logic, auth)
            if batch == 2:
                saved = torch.load(arm / "batch_1.pt", map_location="cpu", weights_only=True)
                learner.set_adapters(obj[0], saved["adapters"])
                obj[1].load_state_dict(saved["value"])
                obj[2].load_state_dict(copy.deepcopy(saved["actor_opt"]))
                obj[3].load_state_dict(copy.deepcopy(saved["value_opt"]))
                same_bits(torch, prior.snapshot(obj), saved)
            return obj, fixed

        ordinary, fixed = start()
        candidate, candidate_fixed = start()
        assert candidate_fixed == fixed
        same_bits(torch, prior.snapshot(ordinary), prior.snapshot(candidate))
        examples = synthetic_checks(torch) if cpu == min(JOBS) else None

        rows, groups, costs = [], [], []
        for job in jobs:
            folder = arm / job["id"]
            record = prior.source(auth, job["key"], True)
            row, group = prior.verify(auth, "audit", job, ordinary[0], torch, folder, guard, record)
            telemetry = prior.pair.load_npz(folder / "physics.npz")
            assert np.isin(telemetry["flags"], [0, 1]).all()
            account = cycle.read(folder / "ACCOUNT.json")
            terminal = account["last_step"]
            collision, arrival, timeout, contact = map(bool, telemetry["flags"][-1])
            distance = float(np.linalg.norm(telemetry["poses"][:2, -1] - record[0]["goal"]))
            cost = collision_cost(
                steps=row["physics"], cap=prior.CAP, complete=(folder / "episode.npz").is_file(),
                collision=collision, contact=contact, arrival=arrival, timeout=timeout,
                in_goal=distance <= .2, early_contact=bool(telemetry["flags"][:-1, [0, 3]].any()),
                boundary=bool(terminal["boundary_sides"]), posture=bool(terminal["domain"]))
            assert row["outcome"] in ("collision", "arrival", "timeout"), row
            assert cost == int(row["outcome"] == "collision"), row
            rows.append(dict(id=row["id"], outcome=row["outcome"], cost=cost, terminal_distance_m=distance,
                             archived_physics=row["physics"], holds=row["autonomous_holds"],
                             telemetry_sha256=row["telemetry_sha256"]))
            groups.append(group)
            costs.append(cost)
        outcomes = [row["outcome"] for row in rows]
        observed, projected = batch_multiplier(costs, 0., .5)
        baseline_meta = cycle.read(arm / f"batch_{batch}.json")
        expected = torch.load(arm / f"batch_{batch}.pt", map_location="cpu", weights_only=True)

        def traced_update(label, obj, action):
            original_step = torch.optim.Adam.step
            traces = []

            def step(optimizer, *args, **kwargs):
                kind = "actor" if optimizer is obj[2] else "value"
                assert optimizer is obj[2 if kind == "actor" else 3]
                key = f"{label}_{kind}_ram_steps"
                gradient = [param.grad.detach().clone() for group in optimizer.param_groups
                            for param in group["params"]]
                counters[key + "_begun"] += 1
                result = original_step(optimizer, *args, **kwargs)
                counters[key] += 1
                traces.append((kind, gradient, copy.deepcopy(prior.snapshot(obj))))
                return result

            with patch.object(torch.optim.Adam, "step", step):
                return action(), traces

        reference, reference_steps = traced_update("ordinary", ordinary, lambda: prior.update(
            ordinary, learner, [group.copy() for group in groups], outcomes, fixed, guard))
        zero_result, zero_steps = traced_update("zero", candidate, lambda: safety_update(
            candidate, learner, [group.copy() for group in groups], outcomes, costs, 0., fixed, guard))
        assert len(reference_steps) == len(zero_steps) == 20
        same_bits(torch, zero_steps, reference_steps, "post-step states and clipped gradients")
        candidate_state = prior.snapshot(candidate)
        same_bits(torch, candidate_state, expected, "archived final state")
        assert learner.M.digest(candidate_state) == reference["state_sha256"]
        same_bits(torch, zero_result, {k: reference[k] for k in zero_result}, "diagnostics")
        reference["model_file_sha256"] = cycle.file_sha(arm / f"batch_{batch}.pt")
        same_bits(torch, reference, baseline_meta, "archived diagnostics")
        guard()
        for path, digest in pins.items():
            assert cycle.file_sha(path) == digest, path
        return dict(trial=trial, batch=batch, rows=rows, archived_inputs_verified_unchanged=len(pins),
                    archive_index_sha256=pins[doc / "RESTORE_INDEX.json"],
                    archive_auth_sha256=pins[auth_file], ordinary_and_zero_lambda_bitwise_equal=True,
                    per_update_state_and_clipped_gradients_compared=len(zero_steps),
                    archived_final_state_bitwise_equal=True,
                    historical_ppo_diagnostics=baseline_meta, collision_fraction=observed,
                    projected_lambda_at_demo_rate_point5=projected, used_lambda=0.,
                    synthetic_checks=examples, torch_threads=1, torch_interop_threads=1)


def worker(cpu):
    counters = dict(native_api_attempts=0, checkpoint_write_attempts=0)
    counters.update({f"{label}_{kind}_ram_steps{suffix}": 0
                     for label in ("ordinary", "zero") for kind in ("actor", "value")
                     for suffix in ("", "_begun")})
    receipt = dict(state="FAILED", counters=counters)
    checks, legacy_requests = 0, []
    original_affinity = os.sched_setaffinity

    def guard():
        nonlocal checks
        state = identity(os.getpid(), cpu)
        checks += 1
        return state

    def pin_legacy(pid, mask):
        if pid not in (0, os.getpid()) or not set(mask) <= {14, 15, cpu}:
            raise RuntimeError(f"Unsupported legacy affinity request: {pid}, {mask}")
        legacy_requests.append(sorted(mask))
        original_affinity(pid, {cpu})

    try:
        receipt["initial_identity"] = guard()
        with patch.object(os, "sched_setaffinity", pin_legacy):
            receipt["result"] = archived_batch(cpu, guard, counters)
        receipt["final_identity"] = guard()
        assert not any(counters[key] for key in ("native_api_attempts", "checkpoint_write_attempts"))
        receipt["state"] = "PASS"
    except Exception:
        receipt["error"] = traceback.format_exc()
    finally:
        receipt.update(affinity_checks=checks, legacy_affinity_requests_remapped=legacy_requests)
        service.write(RUN / f"cpu_{cpu}.json", receipt)
    return int(receipt["state"] != "PASS")


def supervise():
    import supervise_model_validation as resources

    assert identity(os.getpid(), 14)
    with (RUN.parent / "dinner_model.lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        RUN.mkdir()
        receipt = dict(state="FAILED", supervisor=identity(os.getpid(), 14),
                       source_sha256=service.file_sha(ENTRY), children={}, native_runs=0,
                       native_initializations=0, native_physics_steps=0, persistent_updates=0)
        children = {}
        try:
            units = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                             "--state=active,activating,deactivating",
                                             "--no-legend", "--plain"], text=True)
            assert [line.split()[0] for line in units.splitlines() if line.strip()] == [UNIT], units
            props = service.properties(UNIT, ("MainPID", "AllowedCPUs", "EffectiveCPUs", "MemoryMax",
                                              "MemorySwapMax", "InvocationID"))
            assert props["MainPID"] == str(os.getpid()) and props["AllowedCPUs"] == "8-15"
            receipt["service"] = props
            assert props["EffectiveCPUs"] in ("", "8-15") and props["MemorySwapMax"] == "0"
            # This user manager may have no cpuset controller delegation.
            # taskset plus the per-thread sched_getaffinity checks are required in either case.
            receipt["cpu_isolation_enforcement"] = "kernel scheduler affinity; per-thread verified"
            used = int(subprocess.check_output(["du", "-sb", str(resources.RUNS)]).split()[0])
            assert used + OUTPUT_LIMIT + 128 * 2**20 < int(9.95 * 2**30)
            assert shutil.disk_usage(ROOT).free > 40 * 2**30
            resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024, 128 * 1024))
            receipt["stage_runs_bytes_before"] = used
            receipt["isolated_seconds_before_workers"] = resources.wait_for_clear_cores(time.time() + 120)
            resources.check_resources()

            for cpu in JOBS:
                child = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, "-B",
                                          str(ENTRY), str(cpu)], cwd=ROOT)
                children[cpu] = child
                startticks = service.startticks(child.pid)
                assert startticks is not None
                receipt["children"][cpu] = dict(pid=child.pid, startticks=startticks)
            count = 0
            while True:
                resources.check_resources()
                count += 1
                if all(child.poll() is not None for child in children.values()):
                    break
                time.sleep(.25)
            receipt["resource_checks_while_workers_present"] = count
            for cpu, child in children.items():
                row = receipt["children"][cpu]
                row["exit_code"] = child.returncode
                assert service.startticks(child.pid) != row["startticks"]
            assert all(child.returncode == 0 for child in children.values()), receipt["children"]
            for cpu in JOBS:
                row = service.read(RUN / f"cpu_{cpu}.json")
                for phase in ("initial_identity", "final_identity"):
                    assert row[phase]["startticks"] == receipt["children"][cpu]["startticks"]
                    assert row[phase]["pid"] == children[cpu].pid and row[phase]["cpu"] == cpu
                assert row["state"] == "PASS"
            assert service.file_sha(ENTRY) == receipt["source_sha256"]
            assert sum(path.stat().st_size for path in RUN.iterdir()) < OUTPUT_LIMIT - 8192
            receipt["state"] = "PASS"
        except Exception:
            receipt["error"] = traceback.format_exc()
        finally:
            for cpu, child in children.items():
                if child.poll() is None:
                    child.kill()
                child.wait()
                receipt["children"][cpu]["exit_code"] = child.returncode
            receipt["all_workers_exited"] = True
            service.write(RUN / "RESULT.json", receipt)
    return int(receipt["state"] != "PASS")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    sys.exit(supervise() if mode == "supervise" else worker(int(mode)))

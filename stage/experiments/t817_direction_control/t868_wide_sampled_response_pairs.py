"""Four fixed native steering forks of the verified wide sampled controls."""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

import t867_sampled_fork_entry as entry
from three_arm_backup import RECEIPT_STATE, sync


DOC = entry.DOC.with_name("t868_wide_sampled_response_pairs")
RUN = entry.RUN.with_name("t868_wide_sampled_response_pairs")
SOURCE = entry.source
wide = entry.wide
supervisor = entry.supervisor
SIDES = ("negative", "positive")


class PrefixMismatch(RuntimeError):
    pass


def references(auth, contract, panel, logic, actor, guard):
    for folder in (SOURCE.DOC, entry.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    parent = sync.read(SOURCE.RUN/"main_result.json")
    gate = sync.read(entry.RUN/"main_result.json")
    assert parent["qualified"] and gate["qualified"]
    assert parent["policy_sha256"] == auth["t786"]["policy_sha256"]
    assert sync.read(SOURCE.RUN/"INPUT_CONTRACT.json") == contract
    plans = []
    for index, (row, check) in enumerate(zip(parent["rows"], gate["rows"], strict=True)):
        guard()
        task, seed, cut = check["task"], check["seed"], check["cut"]
        assert (task, seed) == (row["task"], row["seed"])
        assert (task, seed, cut) == (auth["training_root_order"][index], auth["seeds"][index],
                                     auth["cut_decisions"][index])
        job = contract["tasks"][task]["job"]
        path = SOURCE.RUN/f"episode_{index:02d}.npz"
        verified = panel.read_episode(logic, actor, path, task, job, policy_seed=seed, record_slot=wide.SLOT)
        assert verified == {key: row[key] for key in verified}
        raw = panel.restore_record(logic, logic.load(path))
        assert int(raw["native_counts"][:cut].sum()) == cut*100
        assert raw["actions"][cut].tolist() == check["original"]
        commands = logic.np.asarray(check["commands"], dtype=logic.np.float32)
        assert commands.tolist() == auth["commands"][index]
        plans.append((task, seed, cut, job, raw, commands))
    assert len(plans) == 2
    return plans


def collect_branch(panel, logic, actor, plan, command, path, partial, guard):
    task, seed, cut, job, raw, _ = plan
    np = logic.np
    worker = logic.Native.worker
    actor.reset_noise()
    actor.sample, actor.rng = True, np.random.default_rng(seed)
    session = None
    peaks, peak = [], 0.
    next_probe = 0.

    def check(physical=False):
        nonlocal next_probe
        now = time.monotonic()
        if now >= next_probe:
            guard()
            next_probe = now + .5

    def charge():
        nonlocal peak
        peak = max(peak, float(np.abs(session.env.data.qpos[:2]).max()))

    def save(target, error=None):
        record = logic.recording.capture(session, task=task, seed=[seed, -1], policy=actor.phash(),
                                         max_abs_xy=peaks, error=error)
        record.update(reference_command=command.copy(), candidate_command=raw["actions"][cut].copy())
        logic.recording.persist(target, panel.store_record(logic, record), limit=wide.SLOT)

    module = worker["module"]
    module.ACTIVE = dict(worker["original"], circle_shift_x_m=0.)
    try:
        session = worker["owner"].Session(job, worker["native"], worker["create"],
                                          worker["wrapper"], check, charge, actor)
        while not session.done():
            index = len(session.rows)
            peak = float(np.abs(session.env.data.qpos[:2]).max())
            check()
            if index <= cut:
                if session.steps != index*100 or not logic.same(session.packet(), raw["states"][index]):
                    raise PrefixMismatch(f"Observation or clock mismatch at {index}")
                if not logic.same(session.hidden[0, 0].numpy(), raw["hidden_before"][index]):
                    raise PrefixMismatch(f"Carry mismatch at {index}")
            if index == cut:
                session.step(forced=command, owner=1)
            else:
                seen, digest = session.step()
                if index < cut and (not logic.same(seen[1], raw["actions"][index])
                                    or not logic.same(digest, raw["hold_sha256"][index])):
                    raise PrefixMismatch(f"Command or native digest mismatch at {index}")
            peaks.append(peak)
            if index <= cut and not logic.same(actor.tape[-1]["innovations"], raw["innovations"][index]):
                raise PrefixMismatch(f"Innovation mismatch at {index}")
        save(path)
    except BaseException as exc:
        if session is not None and not path.exists():
            save(partial, exc)
        raise
    finally:
        if session is not None:
            session.close()


def audit_branch(panel, logic, actor, plan, command, path):
    task, seed, cut, job, raw, _ = plan
    np = logic.np
    same = logic.same
    a = panel.restore_record(logic, logic.load(path))
    shape = logic.record_audit
    assert shape.REQUIRED <= a.keys() and a["record_origin"].item() == "LIVE_NATIVE"
    assert a["record_schema"].item() == "T792_SESSION_FULL_V1"
    assert a["task"].item() == task and a["seed"].tolist() == [seed, -1]
    assert a["policy"].item() == actor.phash() and a["stochastic"].all()
    assert np.flatnonzero(a["ownership"]).tolist() == [cut]
    assert not shape.read_json(a["capture_errors"]) and shape.read_json(a["producer_error"]) is None
    n = len(a["actions"])
    assert cut < n and a["actions"].shape == (n,2) and a["actions"].dtype == np.float32
    assert a["states"].shape == (n,120) and a["states"].dtype == np.float32
    assert same(a["states"][1:], a["next_states"][:-1])
    assert same(a["states"][1:,117:119], a["actions"][:-1]) and not a["states"][0,117:119].any()
    assert same(a["poses"][1:], a["next_poses"][:-1])
    assert a["scene"].item() == job["initial_contract"]["scene_sha256"] == bytes(a["scene_sha256"]).hex()
    for key in ("initial", "goal"):
        assert same(a[key], raw[key])
    for key in ("states", "poses", "hidden_before", "innovations", "locations", "raw_actions", "logp"):
        assert same(a[key][:cut+1], raw[key][:cut+1]), key
    for key in ("actions", "hold_sha256", "native_counts", "next_states", "next_poses"):
        assert same(a[key][:cut], raw[key][:cut]), key
    assert same(a["actions"][cut], command) and same(a["reference_command"], command)
    assert same(a["candidate_command"], raw["actions"][cut])
    assert same(a["innovations"], np.random.default_rng(seed).normal(size=(n,2)))
    proposal = a["raw_actions"].clip(-1,1).astype(np.float32)
    proposal[cut] = command
    assert same(proposal, a["actions"])
    shape.causal(a, actor, logic.L.torch, intervention=cut, autonomous=True, policy_seed=seed)

    terminal = shape.read_json(a["terminal_json"])
    assert terminal["complete"] and not terminal["administrative_censor"]
    assert not a["end_flags"][:-1].any() and a["end_flags"][-1].sum() == 1
    collision, goal, timeout = map(bool, a["end_flags"][-1])
    assert [collision, goal, timeout] == [terminal["collision"], terminal["success"], terminal["timeout"]]
    assert np.all(a["native_counts"][:-1] == 100) and 0 < int(a["native_counts"][-1]) <= 100
    steps, cap = int(a["steps_charged"]), job["case"]["step_cap"]
    assert steps == int(a["native_counts"].sum()) == int(terminal["physics_steps"]) <= int(a["step_cap"]) == cap
    assert not timeout or steps == cap
    assert a["final"].shape == (203,) and same(a["final"][1:3], a["next_poses"][-1,:2])
    assert abs(a["final"][0]-a["initial"][0]-.002*steps) < 1e-9
    remaining = float(np.linalg.norm(a["next_poses"][-1,:2]-a["goal"]))
    assert abs(remaining-float(terminal["remaining_m"])) < 1e-12
    assert not goal or remaining <= .2+1e-12
    endpoints = np.maximum(np.abs(a["poses"][:,:2]).max(1), np.abs(a["next_poses"][:,:2]).max(1))
    assert a["max_abs_xy"].shape == (n,) and np.isfinite(a["max_abs_xy"]).all()
    assert np.all(a["max_abs_xy"] >= endpoints)
    boundary = bool(a["max_abs_xy"].max() > 7)
    return dict(physics=steps, decisions=n, collision=collision, goal=goal, timeout=timeout, boundary=boundary,
                safe=goal and not (collision or timeout or boundary), remaining_m=remaining,
                raw_sha256=sync.file_sha(path)), a


def collect(panel, logic, actor, plans, contract, narrow, auth, deadline):
    cutoff = deadline-35

    def guard():
        if time.time() >= cutoff:
            raise TimeoutError("Fixed native collection cutoff")
        wide.prior.guarded(cutoff)

    progress = dict(reset_attempted=[], reset_checks=[], attempted=[], errors={}, cutoff=None)
    file = RUN/"COLLECTION.json"
    sync.save(file, progress)
    logic.Native.start(wide.prior.study.CPU-8, cutoff)
    try:
        owner, original = wide.install_explicit_reset(logic, narrow, auth)
        try:
            for task, _, _, job, _, _ in plans:
                guard()
                progress["reset_attempted"].append(task)
                sync.save(file, progress)
                assert panel.collect(logic, actor, task, job, 0, deadline, cancel=True,
                                     check_resources=guard, record_slot=wide.SLOT) == "ZERO_STEP_PASS"
                progress["reset_checks"].append(task)
                sync.save(file, progress)
            for index, plan in enumerate(plans):
                for side, command in zip(SIDES, plan[-1], strict=True):
                    guard()
                    key = f"{index:02d}_{side}"
                    progress["attempted"].append(key)
                    sync.save(file, progress)
                    try:
                        collect_branch(panel, logic, actor, plan, command, RUN/f"episode_{key}.npz",
                                       RUN/f"partial_{key}.npz", guard)
                    except PrefixMismatch as exc:
                        progress["errors"][key] = str(exc)
                        sync.save(file, progress)
        except TimeoutError as exc:
            progress["cutoff"] = str(exc)
            sync.save(file, progress)
        except Exception:
            progress["collection_failure"] = traceback.format_exc()
            sync.save(file, progress)
        finally:
            owner.Session = original
    finally:
        assert logic.Native.close() == os.getpid()
    return progress


def summarize(panel, logic, actor, plans, progress, guard):
    np = logic.np
    results, physics, complete, missing = [], 0, 0, 0
    for index, plan in enumerate(plans):
        task, seed, cut, job, _, commands = plan
        rows, traces = {}, []
        for side, command in zip(SIDES, commands, strict=True):
            guard()
            key = f"{index:02d}_{side}"
            path, partial = RUN/f"episode_{key}.npz", RUN/f"partial_{key}.npz"
            attempted = key in progress["attempted"]
            if path.exists():
                assert attempted and not partial.exists() and path.stat().st_size <= wide.SLOT
                row, trace = audit_branch(panel, logic, actor, plan, command, path)
                rows[side] = row
                physics += row["physics"]
                complete += 1
                traces.append(trace)
            else:
                charged = int(logic.load(partial)["steps_charged"]) if partial.exists() else 0
                assert 0 <= charged <= job["case"]["step_cap"] and (attempted or not partial.exists())
                rows[side] = dict(missing=True, attempted=attempted, partial_steps=charged,
                                  raw_sha256=sync.file_sha(partial) if partial.exists() else None)
                physics += charged
                missing += 1
        common, differences = 0, 0
        if len(traces) == 2:
            left, right = traces
            stop = min(len(left["actions"]), len(right["actions"]))
            start = cut+1
            assert logic.same(left["innovations"][:stop], right["innovations"][:stop])
            times = [np.r_[0, trace["native_counts"].astype(np.int64).cumsum()[:-1]] for trace in traces]
            assert logic.same(times[0][start:stop], times[1][start:stop])
            common = stop-start
            difference = left["actions"][start:stop].view(np.uint32) != right["actions"][start:stop].view(np.uint32)
            differences = int(np.any(difference, axis=1).sum())
        qualified = bool(differences and all(row.get("safe", False) for row in rows.values()))
        results.append(dict(task=task, seed=seed, cut_decision=cut, rows=rows,
                            paired_autonomous_rows=common, different_autonomous_rows=differences, qualified=qualified))
    commands = 2+len(progress["reset_attempted"])+len(progress["attempted"])
    return results, dict(native=complete, physics=physics, commands=commands, missing=missing,
                         attempted=len(progress["attempted"]))


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("This experiment permits no optimization or new audit physics")

    assert tuple(auth["training_root_order"]) == SOURCE.TASKS
    assert set(SOURCE.TASKS).isdisjoint(wide.TASKS)
    contract, narrow = wide.contracts(SOURCE.TASKS, auth)
    assert 2*sum(row["job"]["case"]["step_cap"] for row in contract["tasks"].values()) == auth["max_physics"]
    panel, logic, _, factory = wide.prior.study.modules()
    torch = logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor, _ = wide.prior.load_actor(logic.L, wide.prior.PARENT, auth["t786"])
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    wide.SLOT = auth["record_slot_bytes"]
    runtime = factory.install(logic)
    plans = references(auth, contract, panel, logic, actor, guard)
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
        progress = sync.read(RUN/"COLLECTION.json")
    else:
        sync.save(RUN/"INPUT_CONTRACT.json", contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
        progress = collect(panel, logic, actor, plans, contract, narrow, auth, deadline)
    rows, counts = summarize(panel, logic, actor, plans, progress, guard)
    assert counts["physics"] <= auth["max_physics"] and counts["native"] <= auth["max_native"]
    assert counts["commands"] <= auth["max_commands"]
    assert actor.phash() == auth["t786"]["policy_sha256"]
    return dict(state="WIDE_SAMPLED_RESPONSE_PAIRS_MEASURED", families=rows, collection=progress,
                policy_sha256=actor.phash(), both_families_qualified=all(row["qualified"] for row in rows),
                native_physics_steps=counts["physics"], optimizer_steps=0, duration_contract=counts,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")

"""Repeat twelve frozen T786 static cases on both Stage SMT lanes."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import global_static_finish_resume as guarded

fixed, switch = guarded.fixed, guarded.switch
ENTRY = Path(__file__).resolve()
ROOT, DOC = fixed.ROOT, fixed.DOC
NAME = "static_stability_recheck_recovery"
RUN = fixed.RUNS / NAME
AUTH = DOC / "STATIC_STABILITY_RECHECK_RECOVERY_AUTHORIZATION.json"
CPU_POOL = tuple(range(8, 16)) + tuple(range(24, 32))
reset_original = fixed.reset_contract
primary_sample = switch.resource_sample
policy_results = DOC / "STATIC_RESULTS.json"
PROTOCOL = DOC / "STATIC_STABILITY_READONLY.md"
TASK_IDS = (
    "dev_task6_00", "dev_task6_02", "dev_task6_26", "hold_task6_01",
    *(f"t502_field_sector{i}_offset3" for i in range(8)),
)
EXACT_KEYS = ("states", "raw", "location", "actions", "flags", "counts", "poses", "last_pose",
              "hold_sha256", "initial", "final", "goal", "scene", "max_abs_xy")


def sample():
    available, conflicts = primary_sample()
    assert available <= set(CPU_POOL)
    return available, conflicts


switch.ENTRY = ENTRY
switch.STAGE_CPUS = CPU_POOL
switch.resource_sample = sample
fixed.folder = lambda name: RUN
fixed.authorization = lambda name: AUTH
fixed.consumed_attempts = lambda: {
    fixed.read(path)["id"]: path for path in RUN.glob("ATTEMPT_*.json")
}


def pinned_reset(row):
    if row["id"] in TASK_IDS:
        return fixed.read(AUTH)["reference"][row["id"]]["reset"]
    return reset_original(row)


fixed.reset_contract = pinned_reset


def setup_recording(N, stack):
    original_start = N.start

    def start(index, end):
        pid = original_start(index, end)
        owner = N.worker["owner"]
        original = owner.Session.result

        def result(session):
            data = original(session)
            if data["complete"]:
                import mujoco
                env = session.env
                pairs = []
                for k in range(env.data.ncon):
                    item = env.data.contact[k]
                    names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(i))
                             for i in (item.geom1, item.geom2)]
                    if any(name and name.startswith(("real_circle_obs_", "real_rect_obs_")) for name in names):
                        pairs.append(dict(geoms=names, distance_m=float(item.dist)))
                i = int(os.environ["STAGE_STABILITY_CASE"])
                path = RUN / f"CONTACTS_{i:02d}.json"
                assert not path.exists()
                fixed.base.write(path, {**data, "obstacle_contacts": pairs})
            return data

        stack.enter_context(patch.object(owner.Session, "result", result))
        return pid

    stack.enter_context(patch.object(N, "start", start))


def bind(stack, cpu):
    assert os.sched_getaffinity(0) == {cpu}
    with patch.object(fixed.base.affinity.pilot, "POSITIONS", CPU_POOL):
        proof = fixed.base.affinity.lock_affinity(cpu)

    def keep_cpu(pid, requested):
        if pid not in (0, os.getpid()) or not set(requested) <= set(CPU_POOL):
            raise RuntimeError(f"Legacy Stage affinity request outside the registered pool: {requested}")
        assert os.sched_getaffinity(0) == {cpu}

    stack.enter_context(patch.object(os, "sched_setaffinity", keep_cpu))
    sys.path.insert(0, str(ENTRY.parent.parent / "t786_ppo_retention_baseline"))
    import t786_contract as C
    import t786_learner as L
    import t786_native as N
    import t665_native
    stack.enter_context(patch.object(t665_native.G, "_real_affinity", keep_cpu))
    L.torch.set_num_threads(1)
    if "STAGE_STABILITY_CASE" in os.environ:
        setup_recording(N, stack)
    return C, L, N, proof


switch.bind = bind


def register():
    assert not RUN.exists() and not AUTH.exists()
    prior_run = fixed.RUNS / "static_stability_recheck"
    prior_auth = DOC / "STATIC_STABILITY_RECHECK_AUTHORIZATION.json"
    prior = fixed.read(prior_run / "PROGRESS.json")
    assert prior["state"] == "INCOMPLETE" and prior["native_attempts"] == prior["steps_recorded"] == 0
    assert not (prior_run / "GO.json").exists()
    roster = {row["id"]: row for row in fixed.read(fixed.ROSTER)["tasks"]}
    previous = {row["id"]: row["T786"] for row in fixed.read(policy_results)["ordered_results"]}
    rows = [roster[name] for name in TASK_IDS]
    inputs = dict(fixed.read(fixed.base.AUTH)["input_sha256"])
    deps = [ENTRY, Path(switch.__file__), Path(guarded.__file__), Path(guarded.finish.__file__),
            fixed.ENTRY, fixed.ROSTER, fixed.base.ENTRY, fixed.base.AUTH,
            PROTOCOL, policy_results, prior_auth, prior_run / "PROGRESS.json",
            ENTRY.with_name("static_stability_recheck.py"),
            Path(fixed.base.resources.resource_isolation.Phase.__file__)]
    deps.extend(Path(row["job"]["exact_snapshot"]) for row in rows)
    inputs.update({str(path.relative_to(ROOT)): fixed.sha(path) for path in deps})
    reference = {}
    for name in TASK_IDS:
        old = previous[name]
        assert old["outcome"] in ("collision", "timeout")
        assert fixed.sha(ROOT / old["source"]) == old["sha256"]
        inputs[old["source"]] = old["sha256"]
        with np.load(ROOT / old["source"], allow_pickle=False) as raw:
            reset = fixed.reset_values(raw["states"][0], raw["initial"], raw["scene"].item(), raw["goal"])
            assert reset_original(roster[name]) in (None, reset)
            assert all(k in raw for k in EXACT_KEYS)
        reference[name] = dict(source=old["source"], sha256=old["sha256"], reset=reset,
                               outcome=old["outcome"], steps=old["steps"])
    max_physics = sum(row["step_cap"] for row in rows)
    assert max_physics == 763_464
    assignment = {8 + i: [i] for i in range(len(rows))}
    fixed.base.write(AUTH, dict(name=NAME, unit="stage-static-stability-recheck-recovery", row_ids=TASK_IDS,
          model=fixed.read(fixed.ROSTER)["policy"], assignment=assignment,
          max_native=12, max_reset_checks=12, max_physics=max_physics,
          wall_seconds=900, max_cpu_pause_seconds=120, stage_cpus=CPU_POOL,
          own_bytes=16 * 2**20, inputs=inputs, optimizer_updates=0, reference=reference))
    print("Locked 12 tasks, 763464 total physics-step cap", flush=True)


def cold_audit(name, cpu):
    lease = switch.Lease(RUN / "LEASE_audit.u8")
    lease.check(RUN)
    try:
        with patch.object(fixed.base, "bind_library", lambda stack, _: bind(stack, cpu)), \
             patch.object(fixed, "check_resources", lambda _: lease.check(RUN)):
            fixed.audit(name)
    finally:
        lease.close()


def compare_shard(offset, cpu):
    cfg = fixed.read(AUTH)
    results = fixed.read(RUN / "AUDIT.json")["rows"]
    assert os.sched_getaffinity(0) == {cpu} and cpu in sample()[0]
    reviewed = []
    for i in range(offset, offset + 4):
        assert cpu in sample()[0], "Phase masks this Stage physical core"
        row = results[i]
        name = cfg["row_ids"][i]
        prior = cfg["reference"][name]
        assert row["id"] == name
        source = ROOT / prior["source"]
        current = ROOT / row["source"]
        assert fixed.sha(source) == prior["sha256"] and fixed.sha(current) == row["sha256"]
        with np.load(source, allow_pickle=False) as archived, np.load(current, allow_pickle=False) as fresh:
            changed = [key for key in EXACT_KEYS if archived[key].shape != fresh[key].shape
                       or archived[key].dtype != fresh[key].dtype
                       or archived[key].tobytes() != fresh[key].tobytes()]
            counts = fresh["counts"].astype(np.int64)
            ticks = np.r_[0, np.cumsum(counts)]
            points = np.vstack((fresh["poses"], fresh["last_pose"]))[:, :2]
            dt = counts * .002
            late = ticks[:-1] >= ticks[-1] - 10000
            speed = float(np.linalg.norm(np.diff(points, axis=0), axis=1)[late].sum() / dt[late].sum())
        contact = fixed.read(RUN / f"CONTACTS_{i:02d}.json")
        assert contact["physics_steps"] == row["steps"]
        assert contact["collision"] == (row["native_terminal"] == "collision")
        if name.startswith("t502_") and row["outcome"] == "boundary":
            row = {**row, "outcome": row["native_terminal"] if np.abs(points).max() <= 7.5 else "boundary"}
        assert cpu in sample()[0], "Phase masks this Stage physical core"
        reviewed.append(dict(id=name, prior_outcome=prior["outcome"], terminal=row["outcome"],
                             steps=row["steps"], prior_steps=prior["steps"], changed_arrays=changed,
                             bitwise_match=not changed, contacts=contact["obstacle_contacts"],
                             last20s_speed_m_s=speed, remaining_m=row["remaining_m"],
                             source=row["source"], sha256=row["sha256"], archive=prior["source"]))
    print(json.dumps(dict(cpu=cpu, rows=reviewed)), flush=True)


def comparison():
    p = fixed.read(RUN / "PROGRESS.json")
    audit = fixed.read(RUN / "AUDIT.json")
    assert p["state"] == "COMPLETE" and audit["state"] == "AUDIT_PASS"
    assert p["native_attempts"] == len(audit["rows"]) == 12
    assert p["steps_recorded"] == audit["new_physics"] <= 763_464
    free, conflicts = sample()
    preferred = [29, 30, 31]
    cpus = [cpu for cpu in preferred if cpu in free]
    other = sorted(free - set(cpus), reverse=True)
    cpus += other[:3 - len(cpus)]
    assert len(cpus) == 3, conflicts
    def run_shard(pair):
        offset, cpu = pair
        return json.loads(subprocess.check_output(
            ["taskset", "-c", str(cpu), sys.executable, "-B", str(ENTRY), "compare-shard", str(offset), str(cpu)],
            cwd=ROOT, text=True))
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(run_shard, zip((0, 4, 8), cpus, strict=True)))
    rows = [row for group in groups for row in group["rows"]]
    assert [row["id"] for row in rows] == list(TASK_IDS)
    exact = sum(row["bitwise_match"] for row in rows)
    terminals = sum(row["prior_outcome"] == row["terminal"] for row in rows)
    result = dict(state="REPRODUCED" if exact == terminals == 12 else "DIVERGED",
                  rows=rows, exact=exact, same_terminal=terminals,
                  physics=audit["new_physics"], zero_resets=12, optimizer_updates=0,
                  native_and_cold_cpus=sorted({event["cpu"] for event in
                      map(json.loads, (RUN / "CPU_EVENTS.jsonl").read_text().splitlines())
                      if "cpu" in event and event["cpu"] is not None} | {p["supervisor_cpu"]}),
                  archive_audit_cpus=cpus)
    fixed.base.write(RUN / "STABILITY_COMPARISON.json", result)
    fixed.base.write(RUN / "LOCAL_READBACK.json", dict(state="LOCAL_SHA256_READBACK_PASS", members=[
        dict(path=str(f.relative_to(ROOT)), bytes=f.stat().st_size, sha256=fixed.sha(f))
        for f in sorted([*RUN.rglob("*"), AUTH, PROTOCOL]) if f.is_file()]))
    assert all((ROOT / m["path"]).stat().st_size == m["bytes"] and fixed.sha(ROOT / m["path"]) == m["sha256"]
               for m in fixed.read(RUN / "LOCAL_READBACK.json")["members"])
    print(result["state"], exact, terminals, result["physics"], cpus, flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, fixed.stop)
    mode, *args = sys.argv[1:]
    if mode == "register":
        register()
    elif mode == "supervise":
        sys.exit(switch.supervise(NAME))
    elif mode == "worker":
        _, slot, cpu, end = args
        i, = fixed.load_plan(NAME)[2][int(slot)]
        os.environ["STAGE_STABILITY_CASE"] = str(i)
        switch.worker(NAME, int(slot), int(cpu), float(end))
    elif mode == "audit":
        cold_audit(NAME, int(args[1]))
    elif mode == "compare-shard":
        compare_shard(int(args[0]), int(args[1]))
    elif mode == "compare":
        comparison()
    else:
        raise ValueError(mode)

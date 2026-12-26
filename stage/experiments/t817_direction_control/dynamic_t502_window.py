"""Test a single archived exposure cycle on the fixed T502 panel."""

from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import dynamic_t502 as reference
import dynamic_t502_small_motion as small

fixed, leases = reference.fixed, reference.leases
ENTRY = Path(__file__).resolve()
PROTOCOL = fixed.DOC / "DYNAMIC_T502_WINDOW_PROTOCOL.md"
PANEL = PROTOCOL.with_name("DYNAMIC_T502_WINDOW_PANEL.json")
RESULTS = PROTOCOL.with_name("DYNAMIC_T502_WINDOW_RESULTS.json")
REPORT = RESULTS.with_suffix(".md")
CYCLE = 6000
BLOCKS = tuple(f"dynamic_t502_window_{i:02d}" for i in range(7))
FOCUS = ("t502_field_sector5_offset1", "t502_field_sector7_offset2")
CAP = 1460600
original_motion = reference.motion_xy
original_phase_checks = reference.phase_checks


def folder(name):
    assert name in BLOCKS
    return fixed.RUNS / name


def unit(name):
    return f"stage-{name.replace('_', '-')}"


def pinned(path):
    return str(path.relative_to(fixed.ROOT))


def original_rows():
    return [row for i in range(6)
            for row in reference.configuration(reference.name_for(i))[2]]


def archived(run, index, row):
    raw = run / f"episode_{index:02d}.npz"
    physics = run / f"PHYSICS_{index:02d}.f64"
    assert fixed.sha(raw) == row["sha256"]
    assert fixed.sha(physics) == row["physics_sha256"]
    return dict(raw=pinned(raw), physics=pinned(physics), outcome=row["outcome"],
                sha256=row["sha256"], physics_sha256=row["physics_sha256"])


def prepare():
    assert not PANEL.exists() and not any(folder(name).exists() for name in BLOCKS)
    low, high, static = {}, {}, {}
    censored = fixed.RUNS / "dynamic_t502_t786_00_recovery" / "CENSORED_AUDIT.json"
    assert reference.read(censored)["state"] == "CENSORED_TELEMETRY_READBACK"
    small.checked_members(censored.with_name("LOCAL_READBACK.json"))
    for i in range(6):
        run = small.folder(small.BLOCKS[i])
        small.checked_members(run / "LOCAL_READBACK.json")
        audit = reference.read(run / "AUDIT.json")
        assert audit["state"] == "AUDIT_PASS" and audit["amplitude_m"] == .25
        for j, row in enumerate(audit["rows"]):
            low[row["id"]] = archived(run, j, row)
        if i:
            run = fixed.RUNS / reference.name_for(i)
            small.checked_members(run / "LOCAL_READBACK.json")
            for j, row in enumerate(reference.read(run / "AUDIT.json")["rows"]):
                high[row["id"]] = archived(run, j, row)
    assert len(low) == 24 and len(high) == 20
    for row in fixed.read(reference.STATIC)["ordered_results"]:
        if row["id"] in low:
            old = row["T786"]
            assert fixed.sha(fixed.ROOT / old["source"]) == old["sha256"]
            static[row["id"]] = old

    records = {}
    for task in original_rows():
        name = task["id"]
        with np.load(fixed.ROOT / low[name]["raw"], allow_pickle=False) as archive:
            hits = np.flatnonzero(archive["hit_beams"].any(axis=1))
            first = int(archive["counts"][:hits[0]].sum(dtype=np.int64)) if len(hits) else None
        start = (first or 0) // CYCLE * CYCLE
        records[name] = dict(id=name, offset=task["motion"]["offset"], step_cap=task["step_cap"],
                             start=start, end=start+CYCLE, first_archived_hit=first,
                             static=static[name], small=low[name], large=high.get(name))
        assert start < task["step_cap"]
    assert [records[name]["start"] for name in FOCUS] == [0, 12000]
    rest = [name for name in records if name not in FOCUS]
    batches = [list(FOCUS), *(rest[i:i+4] for i in range(0, len(rest), 4))]
    assert len(batches) == len(BLOCKS)
    assert sum(row["step_cap"] for row in records.values()) == CAP
    assert sum(records[name]["step_cap"] for name in FOCUS) == 98809
    contract = dict(model=fixed.read(fixed.ROSTER)["policy"], period_s=12, dt_s=.002,
                    steps_per_cycle=CYCLE, inner_amplitude_m=.25, outer_amplitude_m=.45,
                    max_physics=CAP, max_native=24, rows=records,
                    batches=dict(zip(BLOCKS, batches, strict=True)))
    with PANEL.open("x") as stream:
        json.dump(contract, stream, indent=2)
        stream.write("\n")


def configuration(name):
    panel = fixed.read(PANEL)
    sources = {row["id"]: row for row in original_rows()}
    rows = []
    for task_id in panel["batches"][name]:
        row = sources[task_id]
        window = panel["rows"][task_id]
        motion = dict(row["motion"], window_start=window["start"], window_end=window["end"])
        motion["small_direction_xy"] = (np.asarray(motion["unit_motion_xy"]) * (.25/.45)).tolist()
        rows.append(dict(row, motion=motion, window=window))
    return panel, rows


def plan(name):
    panel, rows = configuration(name)
    cfg = fixed.read(fixed.authorization(name))
    assert cfg["row_ids"] == [row["id"] for row in rows] and cfg["model"] == panel["model"]
    assert cfg["max_physics"] == sum(row["step_cap"] for row in rows)
    return cfg, rows, {int(slot): indices for slot, indices in cfg["assignment"].items()}


def register(name):
    target = fixed.authorization(name)
    assert not target.exists() and not folder(name).exists()
    panel, rows = configuration(name)
    prior = fixed.authorization(small.BLOCKS[-1])
    sources = fixed.read(prior)["inputs"].copy()
    deps = [ENTRY, PROTOCOL, PANEL, prior]
    index = BLOCKS.index(name)
    if index:
        previous = folder(BLOCKS[index-1])
        assert fixed.read(previous / "PROGRESS.json")["state"] == "COMPLETE"
        small.checked_members(previous / "LOCAL_READBACK.json")
        deps.extend((previous / "AUDIT.json", previous / "LOCAL_READBACK.json"))
    sources.update({pinned(path): fixed.sha(path) for path in deps})
    for row in rows:
        card = row["window"]
        for archived_row in (card["small"], card["large"]):
            if archived_row:
                sources[archived_row["raw"]] = archived_row["sha256"]
                sources[archived_row["physics"]] = archived_row["physics_sha256"]
        sources[card["static"]["source"]] = card["static"]["sha256"]
    config = dict(name=name, unit=unit(name), model=panel["model"], optimizer_updates=0,
                  max_physics=sum(row["step_cap"] for row in rows), max_native=len(rows),
                  max_reset_checks=len(rows), assignment={8+i: [i] for i in range(len(rows))},
                  wall_seconds=720, max_cpu_pause_seconds=120, own_bytes=50*2**20,
                  row_ids=[row["id"] for row in rows], inputs=sources)
    leases.verify_inputs(config)
    with target.open("x") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")


def motion_xy(motion, step):
    if motion["window_start"] < step < motion["window_end"]:
        inner = dict(motion, unit_motion_xy=motion["small_direction_xy"])
        return original_motion(inner, step)
    return original_motion(motion, step)


def positions(motion, steps):
    inside = (steps > motion["window_start"]) & (steps < motion["window_end"])
    displacement = np.where(inside, .25, .45) * np.sin(np.pi * steps / (CYCLE//2))
    return np.asarray(motion["origin_xy"]) + np.outer(displacement, motion["unit_motion_xy"])


def phase_checks(post):
    # Reuse the original isolated ray/contact and BVH fixtures for each amplitude.
    row = post.row


    with patch.object(reference, "motion_xy", original_motion):
        extreme = original_phase_checks(post)
        try:
            post.row = dict(row, unit_motion_xy=row["small_direction_xy"])
            reduced = original_phase_checks(post)
        finally:
            post.row = row
    return extreme + reduced




def steps_in(archive):
    return np.r_[0, np.cumsum(archive["counts"], dtype=np.int64)[:-1]]


def saved_physics(path):
    return np.fromfile(path, dtype="<f8").reshape(-1, reference.COLUMNS)


def compare_exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def worker(name, slot, cpu, deadline):
    _, rows, slots = plan(name)
    i, = slots[slot]
    row = rows[i]["window"]
    large = row["large"]
    original_exposure = reference.exposure
    with ExitStack() as stack:
        if large:
            archive = stack.enter_context(np.load(fixed.ROOT / large["raw"], allow_pickle=False))
            physical = saved_physics(fixed.ROOT / large["physics"])
            states, actions, hits = archive["states"], archive["actions"], archive["hit_beams"]

        def exposure(post):
            ranges, rays = original_exposure(post)
            step = post.env.step_count
            if large and step <= row["start"]:
                idx = step // 100
                compare_exact(ranges, states[idx, :48])
                compare_exact(rays, hits[idx])
                pose = physical[step-1, 4:7] if step else archive["start_pose"]
                compare_exact(np.asarray(post.env._pose()[:3]), pose)
                if idx:
                    compare_exact(post.env.prev_action, actions[idx-1])
            return ranges, rays

        stack.enter_context(patch.object(reference, "exposure", exposure))
        stack.enter_context(patch.object(reference, "motion_xy", motion_xy))
        stack.enter_context(patch.object(reference, "phase_checks", phase_checks))
        reference.worker(name, slot, cpu, deadline)


def audit_case(run, i, row, slot, actor, torch, lease):
    start = row["window"]["start"]
    motion = row["motion"]
    ready = fixed.read(run / f"READY_{slot}.json")
    assert ready["steps"] == 0 and ready["resets"][str(i)] == row["job"]["initial_contract"]
    for proof, amplitude, sign in zip(ready["phase_checks"], (.45, .45, .25, .25), (1,-1,1,-1), strict=True):
        expected = np.asarray(motion["origin_xy"]) + sign * amplitude * np.asarray(motion["unit_motion_xy"])
        np.testing.assert_allclose(proof["cylinder"][:2], expected, atol=1e-12, rtol=0)
        assert abs(proof["ray_metres"] - .025) < 1e-11 and proof["contact_probe"]
    raw, native = run / f"episode_{i:02d}.npz", run / f"PHYSICS_{i:02d}.f64"
    done = fixed.read(run / f"DONE_{i:02d}.json")
    assert done["id"] == row["id"] and fixed.sha(raw) == done["sha256"]
    assert fixed.sha(native) == done["physics_sha256"]
    data = saved_physics(native)
    n = len(data)
    assert 0 < n == done["steps"] <= row["step_cap"]
    stamps = np.arange(1, n+1)
    assert np.array_equal(data[:, 0], stamps)
    np.testing.assert_allclose(data[:, 1], stamps*.002, atol=1e-8, rtol=0)
    np.testing.assert_allclose(data[:, 2:4], positions(motion, stamps), atol=1e-12, rtol=0)
    assert (run / f"STEPS_{i:02d}.u8").read_bytes() == b"\x01" * n
    with np.load(raw, allow_pickle=False) as z:
        states, actions, counts, flags, hits = (z[key] for key in ("states","actions","counts","flags","hit_beams"))
        assert len(states) == len(actions) == len(counts) == len(flags) == len(hits)
        assert states.shape[1:] == (120,) and actions.shape[1:] == (2,) and hits.shape[1:] == (48,)
        assert np.all(counts[:-1] == 100) and 1 <= counts[-1] <= 100 and counts.sum() == n
        assert fixed.reset_values(states[0], z["initial"], z["scene"].item(), z["goal"]) == row["job"]["initial_contract"]
        assert not states[0, 117:119].any()
        compare_exact(states[1:, 117:119], actions[:-1])
        assert flags[-1].sum() == 1 and not flags[:-1].any() and not data[:-1, 7:].any()
        assert np.array_equal(flags[-1], data[-1, 7:])
        hidden = None
        actor.reset_noise()
        for j, (packet, action) in enumerate(zip(states, actions, strict=True)):
            if j % 16 == 0:
                lease.check(run)
            proposed, _, hidden, _ = actor.step(torch.from_numpy(packet[None]), hidden)
            compare_exact(action, proposed[0].numpy())

        ticks = steps_in(z)
        robot = np.vstack((z["start_pose"], data[:, 4:7]))
        hit_packet, hit_beam = np.nonzero(hits)
        offsets = np.linspace(-.75*np.pi, .75*np.pi, 48, dtype=np.float32)
        pose = robot[ticks[hit_packet]]
        origin = pose[:, :2] + .48*np.column_stack((np.cos(pose[:, 2]), np.sin(pose[:, 2])))
        yaw = pose[:, 2] + offsets[hit_beam]
        assert np.all(states[hit_packet, hit_beam] < 1.)
        endpoint = origin + (6.*states[hit_packet, hit_beam, None])*np.column_stack((np.cos(yaw), np.sin(yaw)))
        centers = np.vstack((motion["origin_xy"], data[:, 2:4]))
        np.testing.assert_allclose(np.linalg.norm(endpoint-centers[ticks[hit_packet]], axis=1),
                                   motion["radius_m"], atol=5e-6, rtol=0)
        prefix = None
        before = row["window"]["large"]
        if before:
            old = saved_physics(fixed.ROOT / before["physics"])
            matched = min(start, n)
            compare_exact(data[:matched], old[:matched])
            with np.load(fixed.ROOT / before["raw"], allow_pickle=False) as archive:
                use = int(np.count_nonzero(ticks <= start))
                for key in ("states","actions","hit_beams"):
                    compare_exact(z[key][:use], archive[key][:use])
            prefix = matched

        goal_vector = z["goal"] - robot[:, :2]
        distances = np.linalg.norm(goal_vector, axis=1)
        closest = int(np.argmin(distances))
        entry = np.flatnonzero(distances <= .5)
        near = int(entry[0]) if len(entry) else None
        heading = np.arctan2(goal_vector[:, 1], goal_vector[:, 0]) - robot[:, 2]
        heading = np.degrees((heading + np.pi) % (2*np.pi) - np.pi)

    terminal = ("collision","arrival","timeout")[int(np.flatnonzero(flags[-1])[0])]
    assert terminal != "arrival" or distances[-1] <= .2
    assert terminal != "timeout" or n == row["step_cap"]
    assert bool(done["contacts"]) == (terminal == "collision")
    outcome = "boundary" if np.abs(robot[:, :2]).max() > 7.5 else terminal
    hit_ticks = ticks[hits.any(axis=1)]
    return dict(id=row["id"], outcome=outcome, native_terminal=terminal, steps=n,
                contacts=done["contacts"], moving_contact=motion["moving_geom"] in done["contacts"],
                policy_packets_with_hit=len(hit_ticks),
                first_hit_step=int(hit_ticks[0]) if len(hit_ticks) else None,
                last_hit_step=int(hit_ticks[-1]) if len(hit_ticks) else None,
                matched_large_prefix_steps=prefix, closest_step=closest,
                closest_m=float(distances[closest]), final_m=float(distances[-1]),
                first_half_m_step=near, first_half_m_heading_deg=float(heading[near]) if near is not None else None,
                sha256=done["sha256"], physics_sha256=done["physics_sha256"])


def audit(name, cpu):
    cfg, rows, slots = plan(name)
    run = folder(name)
    with ExitStack() as stack:
        lease = leases.Lease(run / "LEASE_audit.u8")
        stack.callback(lease.close)
        _, learner, _, _ = leases.bind(stack, cpu)
        actor = learner.make_actor()
        saved = learner.torch.load(fixed.ROOT / "stage/runs/t786_ppo_retention_baseline/after_batch_4.pt",
                                   map_location="cpu", weights_only=True)
        learner.set_adapters(actor, saved["adapters"])
        actor.sample = False
        actor.rng = None
        assert actor.phash() == cfg["model"]
        stack.enter_context(learner.torch.no_grad())
        results = []
        for slot, (i,) in slots.items():
            lease.check(run)
            results.append(audit_case(run, i, rows[i], slot, actor, learner.torch, lease))
    physics = sum(row["steps"] for row in results)
    assert physics <= cfg["max_physics"]
    fixed.base.write(run / "AUDIT.json", dict(state="AUDIT_PASS", rows=results,
                     policy=cfg["model"], physics=physics,
                     independent_audit_physics=0, optimizer_updates=0))


def summarize():
    panel = fixed.read(PANEL)
    rows = {name: dict(row) for name, row in panel["rows"].items()}
    blocks = []
    physics = 0
    for name in BLOCKS:
        run = folder(name)
        if not (run / "PROGRESS.json").is_file():
            continue
        progress = fixed.read(run / "PROGRESS.json")
        physics += progress["steps_recorded"]
        for p in run.glob("ATTEMPT_*.json"):
            rows[fixed.read(p)["id"]]["attempted"] = True
        if not (run / "LOCAL_READBACK.json").exists():
            continue
        small.checked_members(run / "LOCAL_READBACK.json")
        if progress["state"] == "COMPLETE":
            result = fixed.read(run / "AUDIT.json")
            assert result["state"] == "AUDIT_PASS" and result["policy"] == panel["model"]
            for row in result["rows"]:
                rows[row["id"]]["new"] = row
            blocks.append(name)
    done = sum("new" in row for row in rows.values())
    attempted = sum(row.get("attempted", False) for row in rows.values())
    assert done <= attempted <= 24 and physics <= CAP
    fixed.base.write(RESULTS, dict(planned=24, attempted=attempted, audited=done,
                                  physical_steps=physics, optimizer_updates=0, rows=list(rows.values()),
                                  completed_blocks=blocks))
    labels = {**small.LABELS, None: "缺测"}

    def outcome(row, field):
        return (row.get(field) or {}).get("outcome")

    def tally(group, field):
        counts = Counter(outcome(row, field) for row in group)
        fields = [str(counts[key]) for key in small.OUTCOMES]
        return "／".join(fields)

    lines = ["# T502 全场单周期减幅结果", "",
             f"固定 24 项，已尝试 {attempted} 项，独审及本地读回 {done} 项。"
             f"共 {physics:,}／{CAP:,} 物理步，零训练更新。远端读回待补。", "",
             "各档终局按到达／碰撞／超时／越界排列。", "",
             "| 距离 | 固定项 | 静态 | 恒定 ±0.45 米 | 恒定 ±0.25 米 | 单周期减幅 | 大幅缺测 | 新条件缺测 | 新条件待跑 |",
             "|---|---:|---|---|---|---|---:|---:|---:|"]
    for i, distance in enumerate(("5.204 米", "9.617 米", "12.565 米"), 1):
        group = [row for row in rows.values() if row["offset"] == i]
        counts = [tally(group, name) for name in ("static","large","small","new")]
        lines.append(f"| {distance} | {len(group)} | " + " | ".join(counts) +
                     f" | {sum(not row['large'] for row in group)} | "
                     f"{sum(row.get('attempted', False) and 'new' not in row for row in group)} | "
                     f"{sum(not row.get('attempted', False) for row in group)} |")
    lines.extend(("", "| 原档对照 | 可比项 | 新增到达 | 丢失到达 | 碰撞数变化 |",
                  "|---|---:|---:|---:|---:|"))
    for old, field in (("静态","static"), ("恒定 ±0.45 米","large"), ("恒定 ±0.25 米","small")):
        pairs = [(outcome(row, field), outcome(row, "new")) for row in rows.values()
                 if outcome(row, field) and outcome(row, "new")]
        lines.append(f"| {old} | {len(pairs)} | {sum(a != 'arrival' and b == 'arrival' for a,b in pairs)} | "
                     f"{sum(a == 'arrival' and b != 'arrival' for a,b in pairs)} | "
                     f"{sum(int(b == 'collision')-int(a == 'collision') for a,b in pairs):+d} |")
    records = [row["new"] for row in rows.values() if "new" in row]
    lines.extend(("", f"新条件有 {sum(row['policy_packets_with_hit'] > 0 for row in records)} 项命中移动圆柱，"
                  f"{sum(row['moving_contact'] for row in records)} 项与移动圆柱接触。", "",
                  "| 固定任务 | 减幅物理步 | 静态 | ±0.45 米 | ±0.25 米 | 单周期 | 最近目标距离（米） | 命中包数 |",
                  "|---|---:|---|---|---|---|---:|---:|"))
    for row in rows.values():
        previous = " | ".join(labels[outcome(row, key)] for key in ("static","large","small"))
        new = row.get("new")
        label = labels[new["outcome"]] if new else ("缺测" if row.get("attempted") else "待跑")
        nearest = f'{new["closest_m"]:.6f}' if new else "—"
        hits = new["policy_packets_with_hit"] if new else "—"
        lines.append(f"| {row['id']} | {row['start']}–{row['end']} | {previous} | {label} | {nearest} | {hits} |")
    links = [f"[第 {BLOCKS.index(name)+1} 批独审](../../../runs/t817_direction_control/{name}/AUDIT.json)"
             for name in blocks]
    lines.extend(("", f"[协议]({PROTOCOL.name}) · [固定时窗]({PANEL.name}) · [逐项结果]({RESULTS.name})",
                  "", " · ".join(links)))
    tmp = REPORT.with_suffix(".new")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT)


def execute():
    for name in BLOCKS:
        run = folder(name)
        if run.exists():
            assert fixed.read(run / "PROGRESS.json")["state"] == "COMPLETE"
            if not (run / "LOCAL_READBACK.json").exists():
                reference.report.closeout(name)
            continue
        free, conflicts = leases.resource_sample()
        _, rows = configuration(name)
        assert len(free) >= len(rows) + 1, ("Stage CPU admission", sorted(free), conflicts)
        if not fixed.authorization(name).exists():
            register(name)
        started = subprocess.run(
            ["systemd-run", "--user", "--wait", "--collect", "--unit", unit(name),
             "--working-directory", str(fixed.ROOT), "--property=Type=exec",
             "--property=AllowedCPUs=8-15", "--property=Nice=10",
             "--property=RuntimeMaxSec=730", "--property=KillMode=control-group",
             "--setenv=CUDA_VISIBLE_DEVICES=", "--setenv=OMP_NUM_THREADS=1",
             "--setenv=OPENBLAS_NUM_THREADS=1", "--setenv=MKL_NUM_THREADS=1",
             sys.executable, "-B", str(ENTRY), "supervise", name],
            cwd=fixed.ROOT, check=False)
        if (run / "PROGRESS.json").is_file():
            reference.report.closeout(name)
        summarize()
        assert started.returncode == 0 and fixed.read(run / "PROGRESS.json")["state"] == "COMPLETE", name


def main():
    mode, *args = sys.argv[1:]
    fixed.folder = folder
    fixed.FILE_BYTES = reference.FILE_CAP
    fixed.load_plan = reference.plan = plan
    fixed.consumed_attempts = lambda: {
        fixed.read(path)["id"] for name in BLOCKS for path in folder(name).glob("ATTEMPT_*.json")
    }
    signal.signal(signal.SIGTERM, fixed.stop)
    if mode == "prepare":
        prepare()
    elif mode == "execute":
        execute()
    elif mode == "report":
        summarize()
    elif mode == "supervise":
        leases.ENTRY = ENTRY
        sys.exit(leases.supervise(args[0]))
    elif mode == "audit":
        audit(args[0], int(args[1]))
    elif mode == "worker":
        worker(args[0], int(args[1]), int(args[2]), float(args[3]))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()

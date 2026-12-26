"""Independent geometry audit for T1095 and later gate bundles.

The audit intentionally does not consume producer surface values to compute its
answer.  It reconstructs moving-person coordinates from the immutable layout
card, refreshes the MuJoCo static-world BVH at every saved step, recomputes
contacts and person-to-robot distances on a separate MjData, and then compares
those values with the sealed tick record.  This fixes the earlier audit's two
ambiguities: stale BVH state on non-contact steps and mixing pre/post-step
poses when assigning a contact to a tick.
"""
from __future__ import annotations

import collections
import datetime as dt
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve()
E = ROOT / "stage/experiments/t817_direction_control"
R = ROOT / "stage/runs/t817_direction_control/t1095_gate_v2"
OUT = ROOT / "stage/runs/t817_direction_control/t1096_gate_v1/geometry_audit_fixed"
MJB = ROOT / "stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/assets/phase10_original_scene.mjb"
CPUS = tuple(range(8, 16)) + tuple(range(24, 32))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def refit_world(model, changed):
    """Local copy of the verified static-world refit contract."""
    import mujoco

    assert mujoco.__version__ == "3.9.0"
    changed = set(int(x) for x in changed)
    for i in changed:
        assert int(model.geom_bodyid[i]) == 0
        assert int(model.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        assert np.array_equal(model.geom_quat[i], np.array([1.0, 0.0, 0.0, 0.0]))
        radius, half_height = model.geom_size[i, :2]
        model.geom_rbound[i] = math.sqrt(radius * radius + half_height * half_height)
        model.geom_aabb[i] = [0.0, 0.0, 0.0, radius, radius, half_height]
    adr = int(model.body_bvhadr[0])
    num = int(model.body_bvhnum[0])
    visited = set()

    def visit(local):
        assert 0 <= local < num and local not in visited
        visited.add(local)
        node = adr + local
        children = model.bvh_child[node]
        geom = int(model.bvh_nodeid[node])
        if (children == -1).all():
            assert geom >= 0 and int(model.geom_bodyid[geom]) == 0
            if geom in changed:
                model.bvh_aabb[node, :3] = model.geom_pos[geom]
                model.bvh_aabb[node, 3:] = model.geom_aabb[geom, 3:]
        else:
            boxes = [visit(int(child)) for child in children if child >= 0]
            assert len(boxes) == 2
            low = np.minimum(*(box[:3] - box[3:] for box in boxes))
            high = np.maximum(*(box[:3] + box[3:] for box in boxes))
            model.bvh_aabb[node, :3] = (low + high) * 0.5
            model.bvh_aabb[node, 3:] = np.nextafter((high - low) * 0.5, np.inf)
        return model.bvh_aabb[node].copy()

    visit(0)
    assert len(visited) == num


class IndependentWorld:
    def __init__(self):
        import mujoco
        import t947_range as range_sensor

        self.mj = mujoco
        self.range_sensor = range_sensor
        self.model = mujoco.MjModel.from_binary_path(str(MJB))
        self.model.opt.timestep = 0.002
        self.data = mujoco.MjData(self.model)
        self.persons = [self.model.geom(f"real_circle_obs_{i}").id for i in range(5)]
        g0 = self.persons[0]
        self.parts = [
            i
            for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i]
            and (
                self.model.geom_contype[i] & self.model.geom_conaffinity[g0]
                or self.model.geom_contype[g0] & self.model.geom_conaffinity[i]
            )
        ]
        assert len(self.parts) == 26
        self.start = None
        self.velocity = None

    def reset(self, card):
        # Preserve the simulator's original coordinate convention and hide all
        # non-person scene cylinders exactly as the native fixture does.
        for i in range(1, 22):
            if i not in self.persons:
                self.model.geom_pos[i] = [50.0 + 10.0 * i, 40.0, 0.25]
                adr = int(self.model.body_bvhadr[0])
                num = int(self.model.body_bvhnum[0])
                for node in range(adr, adr + num):
                    if int(self.model.bvh_nodeid[node]) == i and (self.model.bvh_child[node] == -1).all():
                        self.model.bvh_aabb[node, :3] = self.model.geom_pos[i]
        for i, geom in enumerate(self.persons):
            self.model.geom_size[geom, :2] = [card["radius"][i], 0.25]
            self.model.geom_pos[geom] = [*card["origin"][i], 0.25]
        self.start = np.asarray(card["origin"], dtype=float)
        self.velocity = np.asarray(card["velocity"], dtype=float)
        refit_world(self.model, self.persons)

    def at(self, card, qpos, step):
        # Coordinates are x,y, then z.  The saved qpos is the post-step vehicle
        # state, and the person fixture is evaluated at the same post-step index.
        self.model.geom_pos[self.persons, :2] = self.start + (float(step) / 500.0) * self.velocity
        refit_world(self.model, self.persons)
        self.data.qpos[:] = np.asarray(qpos, dtype=float)
        self.mj.mj_forward(self.model, self.data)
        assert self.data.time == 0.0

    def contacts(self):
        pairs = set()
        for c in self.data.contact[: self.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            pairs.add((a, b))
            pairs.add((b, a))
        return pairs

    def person_gap(self, geom, contacts):
        values = []
        for part in self.parts:
            result = self.range_sensor.measure(self.mj, self.model, self.data, part, geom, contacts, False)
            values.append(float(result["gap"]))
        return min(values)

    def audit_tick(self, card, tick):
        step = int(tick["step"])
        self.at(card, tick["qpos"], step)
        contacts = self.contacts()
        names = []
        for geom in self.persons[:2]:
            if any((part, geom) in contacts for part in self.parts):
                names.append(self.model.geom(geom).name)
        names = sorted(names)
        expected = [self.person_gap(geom, contacts) for geom in self.persons[:2]]
        for i, geom in enumerate(self.persons[:2]):
            if self.model.geom(geom).name in names:
                expected[i] = 0.0
        saved_surface = np.asarray(tick["surface"][:2], dtype=float)
        saved_gap = np.asarray(tick["gap"], dtype=float)
        return dict(
            step=step,
            expected_gap=[float(x) for x in expected],
            saved_surface=[float(x) for x in saved_surface],
            saved_gap=[float(x) for x in saved_gap],
            contact_expected=names,
            contact_saved=sorted(tick["contact"]),
            gap_error=float(np.max(np.abs(saved_gap - expected))),
            surface_error=float(np.max(np.abs(saved_surface - expected))),
        )


def episodes_for(reg, worker, workers):
    names = sorted(reg["cards"])
    return [(name, b) for index, name in enumerate(names) for b in range(9) if index % workers == worker]


def worker_main(worker, workers):
    try:
        os.sched_setaffinity(0, {CPUS[worker]})
    except (AttributeError, OSError):
        pass
    reg = read(R / "REGISTRATION.json")
    world = IndependentWorld()
    results = []
    for name, branch in episodes_for(reg, worker, workers):
        card = reg["cards"][name]
        root = next(R.glob(f"physical/slot*/{name}-B{branch}"), None)
        assert root is not None, (name, branch)
        with gzip.open(root / "ticks.jsonl.gz", "rt") as stream:
            ticks = [json.loads(line) for line in stream]
        done = read(root / "DONE.json")
        assert done["name"] == name and int(done["b"]) == branch
        assert len(ticks) == int(done["steps"]) and 500 < len(ticks) <= 900
        world.reset(card)
        counters = collections.Counter()
        max_gap = 0.0
        max_surface = 0.0
        contact_mismatch = 0
        first = None
        for tick in ticks:
            check = world.audit_tick(card, tick)
            max_gap = max(max_gap, check["gap_error"])
            max_surface = max(max_surface, check["surface_error"])
            contact_mismatch += int(check["contact_expected"] != check["contact_saved"])
            counters[tick["status"]] += 1
            if first is None:
                first = check
        results.append(
            dict(
                layout_family_id=name,
                branch=branch,
                steps=len(ticks),
                terminal=done["status"],
                status_counts=dict(counters),
                max_gap_error_m=max_gap,
                max_surface_error_m=max_surface,
                contact_mismatches=contact_mismatch,
                first_step=first["step"],
            )
        )
    write(OUT / f"worker_{worker}.json", dict(worker=worker, episodes=results))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    reg = read(R / "REGISTRATION.json")
    workers = len(CPUS)
    ctx = mp.get_context("spawn")
    jobs = [ctx.Process(target=worker_main, args=(i, workers)) for i in range(workers)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
        assert job.exitcode == 0, job.exitcode
    episodes = []
    for i in range(workers):
        episodes.extend(read(OUT / f"worker_{i}.json")["episodes"])
    episodes.sort(key=lambda z: (z["layout_family_id"], z["branch"]))
    expected = len(reg["cards"]) * 9
    assert len(episodes) == expected and len({(e["layout_family_id"], e["branch"]) for e in episodes}) == expected
    max_gap = max(e["max_gap_error_m"] for e in episodes)
    max_surface = max(e["max_surface_error_m"] for e in episodes)
    mismatches = sum(e["contact_mismatches"] for e in episodes)
    result = dict(
        status="PASS" if max_gap <= 2e-8 and max_surface <= 2e-8 and mismatches == 0 else "FAIL",
        contract="T1096-independent-geometry-v1",
        source_experiment="T1095_gate_v2",
        layouts=len(reg["cards"]),
        episodes=expected,
        physics_steps=sum(e["steps"] for e in episodes),
        max_gap_error_m=max_gap,
        max_surface_error_m=max_surface,
        contact_mismatches=mismatches,
        coordinate_order="x_y_yaw_and_origin_xy_at_step/500",
        bvh_refit="every_saved_post_step",
        contact_time="post_step_qpos_and_post_step_person_pose",
        actor_updates=0,
        optimizer_steps=0,
        physics_steps_added=0,
        training_authorized=False,
        closed_loop_benefit="NOT_MEASURED",
        remote="NOT_VERIFIED",
        source_sha=sha(HERE),
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        episodes_detail=episodes,
    )
    write(OUT / "RESULT.json", result)
    members = sorted(p for p in OUT.iterdir() if p.is_file()) + [HERE, R / "REGISTRATION.json"]
    lines = [f"{p} {sha(p)}" for p in members]
    (OUT / "SHA256.txt").write_text("\n".join(lines) + "\n")
    write(
        OUT / "LOCAL_READBACK.json",
        dict(status=result["status"], result_sha256=sha(OUT / "RESULT.json"), sha256=sha(OUT / "SHA256.txt"),
             files=len(members), actor_updates=0, optimizer_steps=0, remote="NOT_VERIFIED"),
    )
    print(json.dumps({k: result[k] for k in ("status", "layouts", "episodes", "physics_steps", "max_gap_error_m", "max_surface_error_m", "contact_mismatches")}, indent=2))


if __name__ == "__main__":
    main()

"""Two predeclared T502 longest-distance interventions, using the frozen window runner."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import numpy as np

import dynamic_t502_window as window

ref, fixed, leases = window.reference, window.fixed, window.leases
NAME = "dynamic_t502_long_intervention"
ENTRY = Path(__file__).resolve()
RUN = fixed.RUNS / NAME
AUTH = fixed.authorization(NAME)
PROTOCOL = fixed.DOC / (NAME.upper() + "_PROTOCOL.md")
INVENTORY = fixed.RUNS / "memory_weighted_fork"
SOURCES = {key: INVENTORY / key / "main_result.json" for key in
           ("training_geometry_inventory", "arm_drive_height_domain", "vehicle_articulated_bounds", "terminal_geometry")}
IDS = ("t502_field_sector7_offset3", "t502_field_sector4_offset3")
CONTROL = {IDS[0]: ("dynamic_t502_window_06", 1), IDS[1]: ("dynamic_t502_window_04_recovery", 2)}
BRANCH = {IDS[0]: 0, IDS[1]: 41900}
equal = window.compare_exact


def task_rows():
    rows = []
    for task in IDS:
        batch, idx = CONTROL[task]
        original = batch.removesuffix("_recovery")
        row = window.configuration(original)[1][idx]
        assert row["id"] == task and row["step_cap"] == 83766
        assert row["window"]["start"] == 0
        rows.append(row)
    return rows


def control(task):
    batch, idx = CONTROL[task]
    source = fixed.RUNS / batch
    return source / f"episode_{idx:02d}.npz", source / f"PHYSICS_{idx:02d}.f64"


def right_clearance(row):
    # Separating-axis lower bound between an oriented footprint rectangle
    # and a fixed box or the complete swept projection of a moving cylinder.
    scene, height, envelope, shape_result = [fixed.read(p) for p in SOURCES.values()]
    shape = shape_result["shape"]
    scene_hash = row["job"]["initial_contract"]["scene_sha256"]
    assert scene_hash == shape["scene_sha256"] == scene["identity"]["scene_sha256"]
    assert height["identity"]["scene_sha256"] == envelope["identity"]["scene_sha256"] == scene_hash
    objects = scene["obstacles"]
    assert len(objects) == 21 and len(envelope["rows"]) == 26
    assert all(obj["quaternion"] == [1.,0.,0.,0.] for obj in objects.values())
    assert max(obj["position"][2] + obj["size"][2 if obj["kind"] == "box" else 1]
               for obj in objects.values()) <= height["max_obstacle_top_m"] + 1e-8
    ignored = set(height["certified_geometry_ids"])
    motion = row["motion"]
    with np.load(fixed.ROOT / row["window"]["static"]["source"]) as z:
        x, y, yaw = z["poses"][0]
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-forward[1], forward[0]])
    axle_offset = shape["rear_to_target_reference_m"]
    curvature = math.tan(-.80 * shape["center_steer_limit_rad"]) / shape["axle_m"]
    minima = []
    for s in np.linspace(0., .30, 61):
        angle = curvature * s
        direction = math.cos(angle)*forward + math.sin(angle)*left
        lateral = np.array([-direction[1], direction[0]])
        basis = np.array([direction, lateral])
        axes = np.vstack((basis, np.eye(2)))
        center = (np.array([x,y]) + forward*(math.sin(angle)/curvature - axle_offset)
                  + left*((1-math.cos(angle))/curvature) + axle_offset*direction)
        lowest = (float("inf"), "", -1)
        for part in envelope["rows"]:
            if part["id"] in ignored:
                continue
            lo, hi = np.asarray(part["lower_m"]), np.asarray(part["upper_m"])
            midpoint = center + ((lo+hi)/2) @ basis
            support = np.abs(axes @ basis.T) @ ((hi-lo)/2)
            lowest = min(lowest, (float(np.min(7.5-np.abs(midpoint)-support[2:])), "boundary", part["id"]))
            for name, obj in objects.items():
                origin = np.asarray(obj["position"][:2])
                size = np.asarray(obj["size"])
                extent = np.abs(axes) @ size[:2] if obj["kind"] == "box" else size[0]
                if name == motion["moving_geom"]:
                    assert np.allclose(origin, motion["origin_xy"], rtol=0, atol=1e-12)
                    extent = extent + .45*np.abs(axes @ motion["unit_motion_xy"])
                gap = np.max(np.abs(axes @ (midpoint-origin)) - support - extent)
                lowest = min(lowest, (float(gap), name, part["id"]))
        minima.append(dict(rear_arc_m=float(s), gap_m=lowest[0], obstacle=lowest[1], geom=lowest[2]))
    worst = min(minima, key=lambda item: item["gap_m"])
    bound = worst["gap_m"]-.025
    return dict(passed=bound > .002, lower_bound_m=bound, worst=worst, samples=minima,
                above_obstacles=sorted(ignored), domain=height["domain"], physics=0)


def register():
    assert not AUTH.exists() and not RUN.exists()
    prior = fixed.authorization("dynamic_t502_window_06")
    pins = fixed.read(prior)["inputs"].copy()
    deps = [*SOURCES.values(), ENTRY, PROTOCOL, prior, window.RESULTS, window.PANEL, window.ENTRY,
            Path(ref.__file__), Path(leases.__file__)]
    controls = {}
    rows = task_rows()
    for row in rows:
        task = row["id"]
        raw, physics = control(task)
        folder = raw.parent
        window.small.checked_members(folder / "LOCAL_READBACK.json")
        audit = fixed.read(folder / "AUDIT.json")
        card = audit["rows"][CONTROL[task][1]]
        assert card["id"] == task and audit["state"] == "AUDIT_PASS"
        assert fixed.sha(raw) == card["sha256"] and fixed.sha(physics) == card["physics_sha256"]
        static = row["window"]["static"]
        assert fixed.sha(fixed.ROOT/static["source"]) == static["sha256"]
        deps.extend((raw, physics, folder/"AUDIT.json", folder/"LOCAL_READBACK.json", fixed.ROOT/static["source"]))
        controls[task] = card
    gate = right_clearance(rows[0])
    eligible = [task for task in IDS if task != IDS[0] or gate["passed"]]
    cfg = dict(name=NAME, unit=window.unit(NAME), model=fixed.read(window.PANEL)["model"],
               planned=list(IDS), row_ids=eligible, assignment={8+i:[i] for i in range(len(eligible))},
               controls=controls, right_gate=gate, max_physics=83766*len(eligible),
               planned_cap=167532, max_native=len(eligible), max_reset_checks=len(eligible),
               wall_seconds=720, own_bytes=50*2**20, max_cpu_pause_seconds=120, optimizer_updates=0,
               inputs={**pins, **{window.pinned(p):fixed.sha(p) for p in deps}})
    leases.verify_inputs(cfg)
    assert len(leases.resource_sample()[0]) >= len(eligible)+1
    with AUTH.open("x") as out:
        json.dump(cfg, out, indent=2)
        out.write("\n")
    print("admitted", eligible, "right clearance", gate["lower_bound_m"], flush=True)


def plan(name):
    assert name == NAME
    cfg = fixed.read(AUTH)
    rows = [r for r in task_rows() if r["id"] in cfg["row_ids"]]
    assert cfg["row_ids"] == [r["id"] for r in rows] and cfg["max_physics"] == 83766*len(rows)
    return cfg, rows, {int(k):v for k,v in cfg["assignment"].items()}


def worker(slot, cpu, end):
    cfg, rows, slots = plan(NAME)
    idx, = slots[slot]
    row = rows[idx]
    task = row["id"]
    branch = BRANCH[task]
    raw, native = control(task)
    with np.load(raw) as z:
        old_states, old_actions, old_hits = (z[k] for k in ("states","actions","hit_beams"))
    before = window.saved_physics(native)
    with np.load(fixed.ROOT/row["window"]["static"]["source"]) as z:
        origin = z["poses"][0]
    nominal, carries, applied, domain_samples = [], [], [], []
    released = False
    orig_bind, orig_exposure = leases.bind, ref.exposure

    def bind(stack, first_cpu):
        C, L, N, affinity = orig_bind(stack, first_cpu)
        import t665_native
        original_session = t665_native.Base.Session

        class Trial(original_session):
            def step(self):
                nonlocal released
                k = self.steps
                packet = self.packet()
                if k <= branch:
                    equal(packet, old_states[k//100])
                    equal(np.asarray(self.env._pose()[:3]), before[k-1,4:7] if k else origin)
                if nominal:
                    equal(self.previous, self.rows[-1][1])
                    equal(packet[117:119], self.previous)
                    equal(self.hidden[0,0].numpy(), carries[-1])
                original_action = self.q.step

                def action(observation, hidden):
                    nonlocal released
                    a, loc, h, aux = original_action(observation, hidden)
                    value = a[0].numpy().copy()
                    nominal.append(value.copy())
                    carries.append(h[0,0].numpy().copy())
                    if k <= branch:
                        equal(value, old_actions[k//100])
                    active = False
                    if task == IDS[0] and k < 1000:
                        value[0] = min(value[0], .30)
                        value[1] = -.80
                        active = True
                    if task == IDS[1] and branch <= k < branch+5000 and not released:
                        ranges = packet[:48].astype(float)*6.
                        if ranges.min() >= .80 and ranges[22:26].min() >= 1.50:
                            value[0] = max(0., value[0])
                            active = True
                        else:
                            released = True
                    applied.append(active)
                    return L.torch.from_numpy(value[None]), loc, h, aux

                with patch.object(self.q, "step", action):
                    return super().step()

        stack.enter_context(patch.object(t665_native.Base,"Session",Trial))
        return C,L,N,affinity

    def exposure(post):
        ranges, hits = orig_exposure(post)
        k = post.env.step_count
        if k <= branch:
            equal(ranges,old_states[k//100,:48])
            equal(hits,old_hits[k//100])
        return ranges,hits

    original_readback = ref.MovingCylinder.check_readback
    def readback(post, data, step):
        original_readback(post, data, step)
        if data is post.env.data and step and step <= branch:
            pose = np.asarray(post.env._pose()[:3])
            equal(pose, before[step-1,4:7])
            equal(data.geom_xpos[post.geom,:2], before[step-1,2:4])
        if task == IDS[0] and data is post.env.data and 0 < step <= 1000:
            qpos = data.qpos
            cols = post.env.model.jnt_qposadr[7:14]
            domain_samples.append([step, qpos[2], *qpos[3:7], *qpos[cols]])

    with (patch.object(leases, "bind", bind), patch.object(ref, "exposure", exposure),
          patch.object(ref.MovingCylinder,"check_readback",readback),
          patch.object(ref, "motion_xy", window.motion_xy), patch.object(ref,"phase_checks",window.phase_checks)):
        ref.worker(NAME,slot,cpu,end)
    with (RUN/f"DECISIONS_{idx:02d}.npz").open("xb") as out:
        np.savez_compressed(out, nominal=np.asarray(nominal), carries=np.asarray(carries),
                            active=np.asarray(applied), domain=np.asarray(domain_samples))


def audit(cpu):
    cfg, rows, slots = plan(NAME)
    assert right_clearance(task_rows()[0]) == cfg["right_gate"]
    results = []
    with ExitStack() as stack:
        lease = leases.Lease(RUN/"LEASE_audit.u8")
        stack.callback(lease.close)
        _, L, _, _ = leases.bind(stack,cpu)
        actor = L.make_actor()
        saved = L.torch.load(fixed.ROOT/"stage/runs/t786_ppo_retention_baseline/after_batch_4.pt",
                             map_location="cpu",weights_only=True)
        L.set_adapters(actor,saved["adapters"])
        actor.sample=False
        actor.rng=None
        assert actor.phash() == cfg["model"]
        stack.enter_context(L.torch.no_grad())
        for slot, (idx,) in slots.items():
            row = rows[idx]
            task = row["id"]
            cut = BRANCH[task]//100
            raw, original = control(task)
            archive = stack.enter_context(np.load(RUN/f"episode_{idx:02d}.npz"))
            decisions = stack.enter_context(np.load(RUN/f"DECISIONS_{idx:02d}.npz"))
            old = stack.enter_context(np.load(raw))
            ticks = window.steps_in(archive)
            states, actions = archive["states"], archive["actions"]
            live = window.saved_physics(RUN/f"PHYSICS_{idx:02d}.f64")
            before = window.saved_physics(original)
            assert ticks[cut] == BRANCH[task]
            equal(live[:cut*100], before[:cut*100])
            for key in ("states","hit_beams"):
                equal(archive[key][:cut+1], old[key][:cut+1])
            for key in ("actions","counts","flags"):
                equal(archive[key][:cut],old[key][:cut])
            for key in ("goal","scene","initial"):
                equal(archive[key],old[key])
            if task == IDS[0]:
                mask = ticks < 1000
                d = decisions["domain"]
                assert np.array_equal(d[:,0], np.arange(1,min(len(live),1000)+1))
                tilt = np.degrees(2*np.arctan2(np.hypot(d[:,3],d[:,4]),np.hypot(d[:,2],d[:,5])))
                v = cfg["right_gate"]["domain"]
                in_domain = ((d[:,1] >= v["base_z_min"]) & (tilt <= v["tilt_deg_max"])
                             & (np.degrees(abs(d[:,6:])) <= v["joint_degrees"]).all(axis=1))
                domain_bad = int((~in_domain).sum())
            else:
                mask = (ticks >= 41900) & (ticks < 46900)
                clear = (states[:,:48].min(axis=1).astype(float)*6 >= .80) & (
                         states[:,22:26].min(axis=1).astype(float)*6 >= 1.50)
                mask[cut:] &= np.logical_and.accumulate(clear[cut:])
                domain_bad = None
            equal(mask,decisions["active"])
            proposed, recorded_carries = decisions["nominal"], decisions["carries"]
            assert len(proposed) == len(recorded_carries) == len(ticks)
            expected = proposed.copy()
            if task == IDS[0]:
                expected[mask,0] = np.minimum(expected[mask,0],.30)
                expected[mask,1] = -.80
            else:
                expected[mask,0] = np.maximum(expected[mask,0],0.)
            equal(expected,actions)
            equal(proposed[cut],old["actions"][cut])
            step = actor.step
            count = 0

            def reconstructed(packet, hidden):
                nonlocal count
                a, loc, h, aux = step(packet,hidden)
                equal(a[0].numpy(),proposed[count])
                equal(h[0,0].numpy(),recorded_carries[count])
                output = L.torch.from_numpy(expected[count:count+1])
                count += 1
                return output,loc,h,aux

            # The matched control is the window run, verified above.
            audit_row = dict(row,window=dict(row["window"],large=None))
            with patch.object(actor,"step",reconstructed):
                result = window.audit_case(RUN,idx,audit_row,slot,actor,L.torch,lease)
            assert count == len(actions)
            release = next((int(t) for t,m in zip(ticks[cut:],mask[cut:]) if not m), None)
            changed = np.flatnonzero(np.any(expected != proposed,axis=1))
            result.update(branch=BRANCH[task], matched_native_prefix=cut*100,
                          active_holds=int(mask.sum()), changed_holds=len(changed),
                          first_changed_step=int(ticks[changed[0]]) if len(changed) else None,
                          handoff_step=release, first_1000_outside_height_domain=domain_bad,
                          control=cfg["controls"][task]["outcome"])
            if task == IDS[1]:
                goal=archive["goal"]
                def distance(data,k):
                    return float(np.linalg.norm(data[k-1,4:6]-goal))
                end=min(46900,len(live))
                result.update(paired_interval_end=end, original_interval_progress_m=distance(before,41900)-distance(before,end),
                              new_interval_progress_m=distance(live,41900)-distance(live,end))
            results.append(result)
    fixed.base.write(RUN/"AUDIT.json",dict(state="AUDIT_PASS",rows=results,right_gate=cfg["right_gate"],
                     physics=sum(r["steps"] for r in results),optimizer_updates=0,independent_audit_physics=0))


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    fixed.folder = lambda name: RUN if name == NAME else (_ for _ in ()).throw(ValueError(name))
    fixed.load_plan = ref.plan = plan
    fixed.FILE_BYTES = ref.FILE_CAP
    fixed.consumed_attempts = lambda: {fixed.read(p)["id"] for p in RUN.glob("ATTEMPT_*.json")}
    leases.ENTRY = ENTRY
    signal.signal(signal.SIGTERM,fixed.stop)
    if mode == "register":
        register()
    elif mode == "supervise":
        sys.exit(leases.supervise(NAME))
    elif mode == "worker":
        name, slot, cpu, end = args
        assert name == NAME
        worker(int(slot),int(cpu),float(end))
    elif mode == "audit":
        name, cpu = args
        assert name == NAME
        audit(int(cpu))
    elif mode == "closeout":
        ref.report.closeout(NAME)
    else:
        raise ValueError(mode)

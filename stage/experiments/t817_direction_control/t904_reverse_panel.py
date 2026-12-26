"""T904 frozen five-arm comparison on the native-qualified reversed chords."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import copy, hashlib, json, math, os, signal, subprocess, sys, time
import numpy as np

import t903_side as t903
import t895_open_side as t895
import t893_clearance as t893

base, fixed, leases, read = t903.base, t903.fixed, t903.leases, t903.read
core = t903.core
ENTRY = Path(__file__).resolve()
DESIGN = base.DOC / "T904_REVERSE_CHORD_DESIGN_V10.json"
PROTOCOL = base.DOC / "T904_REVERSE_CHORD_PROTOCOL.md"
NAMES = [f"t904_reverse_v10_s{s:02d}_{g}" for s in range(8) for g in ("a_static", "b_dynamic", "c_static", "d_dynamic")]
ARMS = ("t893", "t895", "live", "left", "right")
SCENES = ("static", "dynamic")
PARENT = t890_parent = core.PARENT
SOURCE = t895.DESIGN
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t761_shared_native_transfer"))


def folder(name):
    assert name in NAMES
    return base.BASE / name


def task(i):
    return f"t502_field_sector{i}_offset3"


def make_design():
    assert not DESIGN.exists() and all(not folder(n).exists() and not fixed.authorization(n).exists() for n in NAMES)
    source = read(t895.DESIGN)
    old = read(fixed.RUNS / "t904_reverse_native_zero/CHECKED_RESULTS.json")
    assert old["state"] == "NATIVE_ZERO_PASS" and old["eligible"] == 8
    cards = copy.deepcopy(source["cards"])
    for i in range(8):
        k = task(i)
        j = cards[k]["job"]
        start = j["fullfield_start_pose"]
        goal = j["fullfield_goal_xy"]
        j["fullfield_start_pose"] = [goal[0], goal[1], math.atan2(start[1]-goal[1], start[0]-goal[0])]
        j["fullfield_goal_xy"] = start[:2]
        j.pop("initial_contract", None)
    blocks = {}
    for index, name in enumerate(NAMES):
        i = index // 4
        group = index % 4
        arms = ARMS[:3] if group < 2 else ARMS[3:]
        env = "dynamic" if group in (1,3) else "static"
        blocks[name] = [dict(task=task(i), environment=e, arm=a,
                             seed=None, limit=source["cards"][task(i)]["job"]["case"]["step_cap"])
                        for a in arms for e in (env,)]
    pins = dict(source["inputs"])
    for p in (ENTRY, PROTOCOL, t895.ENTRY, t895.DESIGN, t903.ENTRY, t903.DESIGN,
              t893.ENTRY, t893.DESIGN, fixed.RUNS/"t904_reverse_native_zero/CHECKED_RESULTS.json",
              fixed.RUNS/"t904_reverse_native_zero/LOCAL_READBACK.json",
              Path(__file__).resolve().parents[1]/"t761_shared_native_transfer/t761_geometry.py"):
        pins[base.pin(p)] = fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    base.dump(DESIGN, dict(inputs=pins, cards=cards, blocks=blocks, order=NAMES,
                           arms=ARMS, scenes=SCENES, zero=old, parent=str(PARENT), protocol=base.pin(PROTOCOL)))
    print("locked", len(pins), "jobs", 80, "physics", 6701280, "free", sorted(leases.resource_sample()[0]), flush=True)


def plan(name):
    design = read(DESIGN); cfg = read(fixed.authorization(name))
    jobs = design["blocks"][name]
    rows = [dict(id=f"{name}_{i}_{j['task']}_{j['environment']}_{j['arm']}", job=dict(j), original_global_reset=None,
                 window=next(r for b in t903.base.window.BLOCKS for r in t903.base.window.configuration(b)[1] if r["id"]==j["task"]),
                 spec=j, step_cap=j["limit"]) for i,j in enumerate(jobs)]
    return cfg, rows, {8+i:[i] for i in range(len(jobs))}


def register(name):
    assert not folder(name).exists() and not fixed.authorization(name).exists()
    design = read(DESIGN); jobs = design["blocks"][name]
    idx = NAMES.index(name)
    pins = dict(design["inputs"])
    deps = [DESIGN]
    if idx:
        prev = folder(NAMES[idx-1])
        assert read(prev/"PROGRESS.json")["state"] == "COMPLETE"
        base.window.small.checked_members(prev/"LOCAL_READBACK.json")
        deps += [prev/"AUDIT.json", prev/"LOCAL_READBACK.json"]
    pins.update({base.pin(p): fixed.sha(p) for p in deps})
    cfg = dict(name=name, unit=fixed.unit(name), row_ids=[f"{name}_{i}_{j['task']}_{j['environment']}_{j['arm']}" for i,j in enumerate(jobs)],
               assignment={8+i:[i] for i in range(len(jobs))}, max_physics=sum(j["limit"] for j in jobs),
               max_native=len(jobs), max_reset_checks=len(jobs), wall_seconds=900,
               max_cpu_pause_seconds=120, own_bytes=90*2**20, optimizer_updates=0, inputs=pins)
    leases.verify_inputs(cfg)
    with fixed.authorization(name).open("x") as f: json.dump(cfg,f,indent=2);f.write("\n")


def model(L, arg, full=False):
    path, arm = arg if isinstance(arg, tuple) else (arg, "t895")
    # Construct the immutable T889 actor directly, then apply the archived
    # readout layer. This avoids changing any archived module identity while
    # loading the five frozen arms in one process.
    import t890_calibration as t890
    q, = t890.original_model(L, path, full)
    if arm == "t893":
        return (t893.attach(q, L.torch, sys.argv[1] == "audit"),)
    if arm == "t895":
        gain = read(t895.DESIGN)["identity"]["calibration"]["gain"]
        return (t895.attach(q, L.torch, gain, sys.argv[1] == "audit"),)
    parent, reset = q.location, q.reset_noise
    state=[]; radius=t895.RADIUS
    def clear(): reset(); state.clear()
    def location(h,n):
        mu=parent(h,n); obs=n*q.scale+q.mean; rays=6*obs[...,:48].clamp(0.,1.); dist=obs[...,96]*10
        if not state: state.append((t903.core.smooth((dist-10.5)/1.5).detach(),float(dist[0])))
        gate,d0=state[0]
        c=(rays.unfold(-1,3,1).amin(-1)[...,23:39].mean(-1)-rays.unfold(-1,3,1).amin(-1)[...,7:23].mean(-1))/radius*gate if arm=="live" else gate*(1. if arm=="left" else -1.)
        c=c.clamp(-1.,1.); alpha=c.abs()*t903.core.smooth((dist-9)/2)*t903.core.smooth(rays[...,8:40].amin(-1)/radius-1.)
        turn=(1.35*(L.torch.pi*obs[...,97]+(L.torch.pi/3)*c).sin()/read(t895.DESIGN)["identity"]["calibration"]["gain"]).tanh()
        return L.torch.stack((mu[...,0],mu[...,1]+alpha*(turn-mu[...,1])),-1)
    q.reset_noise=clear; q.location=location
    return (q,)


def reverse_open_session(design, task, state, guard, directory):
    Type=state["owner"].F.FieldSession
    card=design["cards"][task]; job=card["job"]
    state["module"].ACTIVE=dict(state["original"],circle_shift_x_m=job["circle_shift_x_m"])
    s=state["owner"].Session(job,state["native"],state["create"],state["wrapper"],guard,base.core.forbid,None)
    identity=base.core.inspect_reset(s)
    assert identity["scene_sha256"]==card["reset"]["scene_sha256"]
    assert identity["goal_xy"]==job["fullfield_goal_xy"]
    np.testing.assert_allclose(identity["actual_execution_pose"],job["fullfield_start_pose"],rtol=0,atol=1e-12)
    assert not s.env._collision() and s.steps==0 and s.env.data.time==0
    return s, identity


def run_worker(name, slot, cpu, end):
    job = read(DESIGN)["blocks"][name][slot-8]
    # The shared collector is the audited T887 harness; selecting DYNAMIC for
    # one row keeps static and dynamic denominators separate.
    with patch.object(base, "DYNAMIC", [name] if job["environment"] == "dynamic" else []), \
         patch.object(base, "model", model), patch.object(base, "DESIGN", DESIGN), patch.object(base, "open_session", reverse_open_session), \
         patch.object(base, "source_model", lambda n,j: (PARENT, j["arm"])), \
         patch.object(base, "folder", folder), patch.object(base, "load_plan", plan), \
         patch.object(base, "ENTRY", ENTRY):
        # T887 worker loads arm from job only through model; set the tuple path.
        base.worker(name, slot, cpu, end)


def audit(name, cpu):
    job = read(DESIGN)["blocks"][name][0]
    with patch.object(base, "DYNAMIC", [name] if job["environment"] == "dynamic" else []), \
         patch.object(base, "model", model), patch.object(base, "DESIGN", DESIGN), patch.object(base, "open_session", reverse_open_session), \
         patch.object(base, "source_model", lambda n,j: (PARENT, j["arm"])), \
         patch.object(base, "folder", folder), patch.object(base, "load_plan", plan):
        base.audit(name, cpu)


def execute(name):
    if not fixed.authorization(name).exists(): register(name)
    jobs = read(DESIGN)["blocks"][name]
    assert len(leases.resource_sample()[0]) >= len(jobs)+1
    r = subprocess.run(["systemd-run", "--user", "--wait", "--collect", "--unit="+fixed.unit(name),
        "--working-directory="+str(fixed.ROOT), "--property=AllowedCPUs=8-15", "--property=Nice=10",
        "--property=RuntimeMaxSec=900", "--property=KillMode=control-group",
        "--setenv=CUDA_VISIBLE_DEVICES=", "--setenv=OMP_NUM_THREADS=1", "--setenv=OPENBLAS_NUM_THREADS=1",
        "--setenv=MKL_NUM_THREADS=1", sys.executable, "-B", str(ENTRY), "supervise", name])
    assert r.returncode == 0 and read(folder(name)/"PROGRESS.json")["state"] == "COMPLETE"


def main():
    mode, *args = sys.argv[1:]
    fixed.folder = folder; fixed.load_plan = plan; fixed.FILE_BYTES = 8*2**20
    base.folder = folder; base.load_plan = plan; base.ENTRY = ENTRY; base.DESIGN = DESIGN
    base.source_model = lambda n,j: (PARENT, j["arm"]); base.model = model
    fixed.consumed_attempts = lambda: {
        json.loads(p.read_text())["id"]
        for n in NAMES for p in folder(n).glob("ATTEMPT_*.json")
    }
    leases.ENTRY = ENTRY
    if mode == "prepare": return make_design()
    if mode == "supervise": return leases.supervise(args[0])
    if mode == "worker": return run_worker(args[0], int(args[1]), int(args[2]), float(args[3]))
    if mode == "audit": return audit(args[0], int(args[1]))
    if mode == "execute":
        for name in NAMES: execute(name)
        return
    raise ValueError(mode)


if __name__ == "__main__": main()

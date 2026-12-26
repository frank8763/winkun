"""One fixed, empirically calibrated neural readout for the paired T502 regression."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import time
import numpy as np
import t889_resume as rr

trial, base, fixed, leases = rr.trial, rr.base, rr.fixed, rr.leases
read = base.read
ENTRY = Path(__file__).resolve()
PROTOCOL = base.DOC / "T890_CALIBRATION_PROTOCOL.md"
DESIGN = base.DOC / "T890_CALIBRATION_DESIGN.json"
PARENT = base.BASE / "t889_continuous_b2/trained.pt"
REPORT = fixed.RUNS / "t889_horizon_report"
NAMES = [f"t890_cal_panel_{i:02d}" for i in range(8)]
SOURCES = [base.BASE / f"t889_continuous_b{i}" for i in (1, 2)]
original_model = base.model


def folder(name):
    assert name in NAMES
    return base.BASE / name


def fit():
    samples = []
    paths = []
    for run in SOURCES:
        for path in sorted(run.glob("roll_*/ep_*/trace.npz")):
            paths.append(base.pin(path))
            with np.load(path) as z:
                step = np.diff(np.vstack((z["poses"], z["last_pose"])), axis=0)
                ds = np.linalg.norm(step[:, :2], axis=1)
                selected = (z["counts"] == 100) & (ds >= .0006)
                yaw = np.arctan2(np.sin(step[:, 2]), np.cos(step[:, 2]))
                samples.append(np.column_stack((z["actions"][selected], ds[selected] / .2,
                                                yaw[selected] / ds[selected])))
    assert len(paths) == 16
    drive, steer, speed, curvature = np.vstack(samples).T
    slope, intercept = np.linalg.lstsq(np.column_stack((drive, np.ones_like(drive))), speed, rcond=None)[0]
    gain = np.linalg.lstsq(steer[:, None], curvature, rcond=None)[0][0]
    cruise = (.12 - intercept) / slope
    assert slope > 0 and 0 < cruise < 1 and gain > 0
    return dict(slope=float(slope), intercept=float(intercept), gain=float(gain), cruise=float(cruise),
                count=len(speed), paths=paths)


def prepare():
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    old = read(trial.DESIGN)
    pins = dict(old["inputs"])
    for path in [*SOURCES, rr.COLD_RUN, REPORT]:
        receipt = path / "LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        pins[base.pin(receipt)] = fixed.sha(receipt)
        for m in read(receipt)["members"]:
            pins[m["path"]] = m["sha256"]
    for dep in (ENTRY, PROTOCOL, Path(rr.__file__), trial.DESIGN, rr.DESIGN, PARENT):
        pins[base.pin(dep)] = fixed.sha(dep)
    leases.verify_inputs(dict(inputs=pins))
    blocks = {n: [dict(j, arm="calibrated") for j in old["blocks"][f"t889_continuous_panel_{i:02d}"]]
              for i, n in enumerate(NAMES)}
    all_jobs = sum(blocks.values(), [])
    assert len(all_jobs) == len(set((j["task"], j["environment"]) for j in all_jobs)) == 48
    assert sum(j["limit"] for j in all_jobs) == 2921200
    parent = read(PARENT.parent / "AUDIT.json")["update"]
    assert parent["checkpoint"] == fixed.sha(PARENT)
    calibration = fit()
    assert set(calibration["paths"]) <= set(pins)
    identity = dict(parent=parent["final"], code=fixed.sha(ENTRY), calibration=calibration)
    policy = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    base.dump(DESIGN, dict(inputs=pins, cards=old["cards"], roots={}, blocks=blocks, order=NAMES,
                           identity=identity, policy=policy))
    print("locked", len(pins), "policy", policy, {k:v for k,v in calibration.items() if k != "paths"},
          "free Stage cores", sorted(leases.resource_sample()[0]), flush=True)


def smooth(t):
    t = t.clamp(0., 1.)
    return t.square() * (3. - 2. * t)


def model(learner, path, full=False):
    assert not full and path == PARENT
    q, = original_model(learner, path)
    design = read(DESIGN)
    identity = design["identity"]
    assert identity["parent"] == q.phash() and identity["code"] == fixed.sha(ENTRY)
    assert hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() == design["policy"]
    weights = identity["calibration"]
    torch = learner.torch
    parent_location = q.location

    def location(h, n):
        mu = parent_location(h, n)
        obs = n * q.scale + q.mean
        front = 6. * obs[..., 22:26].amin(dim=-1)
        distance = 10. * obs[..., 96].clamp_min(0.)
        bearing = torch.pi * obs[..., 97]
        visibility = smooth(front - .5)
        drive = mu[..., 0] + .90 * visibility * (weights["cruise"] - mu[..., 0]).relu()
        feature = (.5 + 1.6 / (distance + .6)) * bearing.sin()
        residual = torch.tanh(feature / weights["gain"]) - mu[..., 1]
        steer = mu[..., 1] + .95 * visibility * smooth(4. - distance) * residual
        return torch.stack((drive, steer), -1)

    q.location = location
    q.phash = lambda: design["policy"]
    return (q,)


def configure():
    trial.configure()
    base.ENTRY = leases.ENTRY = ENTRY
    base.DESIGN = DESIGN
    base.TRAIN, base.EVAL, base.DYNAMIC = [], NAMES, []
    base.folder = fixed.folder = rr.folder = folder
    leases.bind = rr.live_bind
    base.source_model = lambda name, job: PARENT
    base.model = model
    fixed.consumed_attempts = lambda: {read(p)["id"] for n in NAMES for p in folder(n).glob("ATTEMPT_*.json")}


def execute():
    for name in NAMES:
        run = folder(name)
        if not run.exists():
            deadline = time.monotonic() + 120
            while len(leases.resource_sample()[0]) < 7:
                assert time.monotonic() < deadline, "Stage physical core admission"
                time.sleep(1)
        base.execute(name)
        base.window.small.checked_members(run / "LOCAL_READBACK.json")
        audit = read(run / "AUDIT.json")
        assert audit["state"] == "AUDIT_PASS" and len(audit["rows"]) == 6
        assert all(r["policy"] == read(DESIGN)["policy"] for r in audit["rows"])
        print(name, audit["physics"], "checked", [(r["task"][17:], r["outcome"]) for r in audit["rows"]], flush=True)


def main():
    mode, *args = sys.argv[1:]
    if mode == "prepare":
        return prepare()
    configure()
    if mode == "execute":
        assert not args
        return execute()
    name = args[0]
    assert name in NAMES
    if mode == "supervise":
        sys.exit(leases.supervise(name))
    elif mode == "worker":
        job = read(DESIGN)["blocks"][name][int(args[1])-8]
        with patch.object(base, "DYNAMIC", [name] if job["environment"] == "dynamic" else []):
            base.worker(name, int(args[1]), int(args[2]), float(args[3]))
    elif mode == "audit":
        assert fit() == read(DESIGN)["identity"]["calibration"]
        with patch.object(base, "review_episode", trial.evaluation_review):
            base.audit(name, int(args[1]))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()

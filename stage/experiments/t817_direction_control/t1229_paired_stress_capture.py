"""T1229 unique paired capture. Predictions are sealed before label decoding."""
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import math
import os
import time
import traceback

import numpy as np

import t1097_returns as old
from t1178_control import D, R, S, health, locked, put, rel, sha

TASK = "T1229"
OUT = R / "t1229_paired_stress_risk"
CAP = OUT / "capture"
REG = OUT / "REGISTRATION.json"


def design():
    cards = {}
    splits = {}
    for j in range(60):
        fam = f"T1229-F{j:04d}"
        split = "TRAIN" if j < 24 else "CALIBRATION" if j < 36 else "DEVELOPMENT" if j < 48 else "HOLDOUT"
        splits[fam] = split
        num = 1228000 + j
        gen = np.random.default_rng([1228, num])
        u = gen.uniform
        a, b = u(-3.61, -1.32), u(-1.77, 1.41)
        s = 1 if j % 2 == 0 else -1
        rx, ry = u(-.294, -.106), u(.946, 1.014)
        fx, fy = u(.537, .636), u(.997, 1.086)
        slow, front = u(.164, .220), u(.199, .246)
        fast = (ry - .525) / u(1.33, 1.53)
        goal = [a + u(1.675, 1.811), b + s * u(-.065, .065)]
        base = dict(
            pose=[a, b, 0.], goal=goal, limit=900,
            origin=[[a + fx, b + s * fy], [a + rx, b - s * ry],
                    [a + 2.86, b + s * 1.13], [a + 3.17, b - s * 1.63],
                    [a + 3.72, b + s * .18]],
            velocity=[[0., -s * front], [0., s * slow], [0., 0.], [0., 0.], [0., 0.]],
            radius=[.22, .22, .21, .21, .21], family=num, layout=fam,
            mirror=int(s < 0), speed=0, split=split, edge=False,
        )
        cards[fam + "-base"] = dict(base, variant="base", delta_sign=0)
        cards[fam + "-shift"] = dict(base, variant="shift", delta_sign=1 if j % 2 == 0 else -1)
    return cards, splits


def capture_one(engine, folder, name, guard, model, pair_initial):
    _, panel, surface, mj, plant = engine
    folder.mkdir(parents=True)
    c = design()[0][name]
    q = old.actor(model)
    with old.n.session(engine, folder, name, guard), ExitStack() as stack:
        s, limits = old.n.session(engine, folder, name, guard).__enter__()  # pragma: no cover


def run_one(engine, folder, name, guard, model, initial_hash):
    _, panel, surface, mj, plant = engine
    folder.mkdir(parents=True)
    c = design()[0][name]
    q = old.actor(model)
    with old.n.session(engine, folder, name, guard) as (s, limits), ExitStack() as stack:
        e = s.env
        m = e.model
        gs = [m.geom(t).id for t in panel.NAMES]
        base_xy = np.array(c['origin']) + np.arange(901)[:, None, None] * .002 * np.array(c['velocity'])
        xy = base_xy.copy()
        if c['variant'] == 'shift':
            steps = np.arange(901, dtype=float)
            xy[:, 1, 1] += c['delta_sign'] * .16 * np.maximum(steps - 500., 0.) * .002
        place = panel.fixture(m, gs, xy)
        pairs = surface.prior.geometry_pairs(e)
        scratch = mj.MjData(m)
        assert len(pairs) == 78
        inner = deque([old.n.raw(s, mj, gs)] * 4, maxlen=4)
        first = old.x.digest(old.n.frame(s, inner, limits))
        if initial_hash is not None:
            assert first == initial_hash, (name, first, initial_hash)
        decisions = stack.enter_context((folder / 'decisions.jsonl').open('x'))
        ticks_file = stack.enter_context(gzip.open(folder / 'ticks.jsonl.gz', 'xt', compresslevel=1))
        frames, raw_ticks = [], []
        while s.steps < 900:
            guard.check(True)
            k = s.steps // 100
            f = old.n.frame(s, inner, limits)
            frames.append(f)
            a = q.step(np.array(f['packet'])).tolist()
            old.x.line(decisions, dict(frame=f, query=a, command=dict(a=a, source='frozen'), k=k,
                                       prediction_only=True,
                                       observation_hash=old.x.digest([r['packet'] for r in frames[-6:]]) if k >= 5 else None))
            u = np.asarray(a, dtype='f4')
            for _ in range(100):
                guard.check()
                place(s.steps + 1)
                s.obs, reward, s.term, s.trunc, s.info = s.native.step_checked(e, u)
                s.steps += 1
                step = int(e.step_count)
                assert step == s.steps and np.array_equal(e.data.geom_xpos[gs, :2], xy[step])
                rec = plant.get_last_step_record(e.data)
                assert rec['physics_calls'] == 1
                flags = [bool(s.info['collision']), bool(s.info['reach_goal']), bool(s.trunc), bool(max(abs(e.data.qpos[:2])) > 7.5)]
                status = 'collision' if flags[0] else 'offroad' if flags[3] else 'arrival' if flags[1] else 'timeout' if flags[2] else 'running'
                gap = surface.snapshot(mj, m, scratch, pairs, e.data.qpos, False)[:2].tolist()
                contact = sorted(panel.base.ref.contacts(e, mj)) if flags[0] else []
                for i, t in enumerate(panel.NAMES[:2]):
                    if t in contact:
                        gap[i] = 0.
                terms = [float(s.info['reward_' + t]) for t in old.TERMS]
                assert abs(sum(terms) - reward) < 1e-10 and math.isfinite(reward)
                z = dict(reward=float(reward), terms=terms, step=step, time=float(e.data.time), gap=gap,
                         status=status, contact=contact, flags=flags,
                         center=[rec['rear_mean'], rec['center_steer']], entered=rec['action_entering_dense_step'],
                         ctrl=e.data.ctrl[limits['actuator_indices']].tolist(), qpos=e.data.qpos.tolist(), surface=surface.snapshot(mj, m, scratch, pairs, e.data.qpos, False).tolist())
                old.x.line(ticks_file, z)
                raw_ticks.append(z)
                if status != 'running':
                    break
                if step % 100 in (97, 98, 99, 0):
                    inner.append(old.n.raw(s, mj, gs))
            s.previous = u
            s.pn = _ + 1
            if status != 'running':
                break
        old.x.write(folder / 'DONE.json', dict(name=name, variant=c['variant'], steps=s.steps, status=status,
                                               prediction_rows=len(frames), labels_read=False,
                                               initial_hash=first, decision_sha=old.x.sha(folder / 'decisions.jsonl'),
                                               ticks_sha=old.x.sha(folder / 'ticks.jsonl.gz')))
        return s.steps, first


class Guard:
    def __init__(self, parent):
        self.parent = parent
        self.last = 0.

    def check(self, force=False):
        now = time.monotonic()
        if force or now - self.last > .05:
            assert os.sched_getaffinity(0) == {14} and os.getppid() == self.parent
            assert not (OUT / 'STOP').exists() and now - START < 900
            self.last = now


def next_free(base):
    if not base.exists():
        return base
    for i in range(2, 100):
        p = base.with_name(base.stem + f'_V{i}' + base.suffix)
        if not p.exists():
            return p
    raise RuntimeError(f'no free continuation filename for {base}')


def main():
    global START
    START = time.monotonic()
    with locked():
        assert REG.is_file() and not (OUT / 'CAPTURE_RESULT.json').exists()
        reg_sha = sha(REG)
        resource = health()
        CAP.mkdir(exist_ok=True)
        start_path = next_free(OUT / 'CAPTURE_START.json')
        put(start_path, dict(task=TASK, registration=reg_sha, pid=os.getpid(), started_ns=time.time_ns(), resources=resource))
        cards, splits = design()
        members = [n for n, c in sorted(cards.items()) if splits[c['layout']] != 'HOLDOUT']
        pair_index = {fam: [fam + '-base', fam + '-shift'] for fam in sorted(splits) if splits[fam] != 'HOLDOUT'}
        pair_path = next_free(OUT / 'PAIR_INDEX.json')
        put(pair_path, dict(task=TASK, registration=reg_sha, splits=splits, pairs=pair_index, labels_read=False))
        parent = os.getppid()
        guard = Guard(parent)
        model = old.state()
        initial = {}
        steps = 0
        try:
            (CAP / 'native').mkdir(parents=True, exist_ok=True)
            with patch.object(old.x, 'design', lambda: cards):
                with old.native(CAP / 'native', guard, False, 14) as engine:
                    for fam in sorted(splits):
                        if splits[fam] == 'HOLDOUT':
                            continue
                        for suffix in ('-base', '-shift'):
                            name = fam + suffix
                            folder = CAP / name
                            if name.endswith('-base'):
                                # Establish the shared six-frame pre-intervention state.
                                steps_i, h = run_one(engine, folder, name, guard, model, None)
                                initial[fam] = h
                            else:
                                steps_i, h = run_one(engine, folder, name, guard, model, initial[fam])
                            steps += steps_i
                            assert steps <= 86400
        except BaseException:
            put(OUT / ('FAILURE_capture_' + str(time.time_ns()) + '.json'), dict(task=TASK, registration=reg_sha,
                traceback=traceback.format_exc(), physical_steps=steps, labels_read=False, resources=health()))
            raise
        decision_files = sorted(CAP.glob('T1229-F*-*/decisions.jsonl'))
        assert len(decision_files) == 96
        seal = {rel(p): sha(p) for p in decision_files}
        put(OUT / 'PREDICTIONS_SEALED.json', dict(task=TASK, registration=reg_sha, labels_read=False,
                                                 decisions=seal, count=len(seal), sealed_ns=time.time_ns()))
        os.sched_setaffinity(0, {14})
        result = dict(task=TASK, status='CAPTURE_COMPLETE_LABELS_PENDING', registration=reg_sha,
                      physical_steps=steps, trajectories=len(decision_files), pairs=48,
                      labels_read=False, actor_updates=0, critic_updates=0, optimizer_steps=0,
                      training_authorized=False, resources=health())
        put(OUT / 'CAPTURE_RESULT.json', result)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

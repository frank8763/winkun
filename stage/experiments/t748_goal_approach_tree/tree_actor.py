"""One deterministic causal gate over two immutable neural policies."""
import copy, json, math
from pathlib import Path
import t703_actor as Base

torch, np, digest = Base.torch, Base.np, Base.digest
_SINGLE_FROZEN = Base.frozen
ARCH = 'T748_causal_stagnation_two_frozen_neural_policies'
POLICY_STEP_CALLS = 0
CONFIG = dict(stall_ticks=2000, progress_m=.05, recovery_min_ticks=500,
              recovery_max_ticks=2500, recovery_progress_m=.10,
              cooldown_ticks=1000, max_entries=2, near_goal_m=.30, approach_m=2.0)


class Gate:
    def __init__(self, config):
        assert config == CONFIG
        self.c = dict(config)
        self.tick = self.last_progress = self.enter_tick = self.cool_until = 0
        self.entries = self.mode = 0
        self.reference = self.entry_distance = 0.
        self.first = True

    def update(self, distance, previous_native):
        assert math.isfinite(distance) and 0 <= distance <= 20.00001
        assert 0 <= previous_native <= 100
        if self.first:
            assert previous_native == 0
            self.reference = distance
            self.first = False
        else:
            assert previous_native > 0
        self.tick += previous_native
        if distance <= self.reference - self.c['progress_m']:
            self.reference = distance
            self.last_progress = self.tick
        reason = 0
        if self.mode:
            age = self.tick - self.enter_tick
            improved = self.entry_distance - distance >= self.c['recovery_progress_m']
            if age >= self.c['recovery_min_ticks'] and improved:
                self.mode = 0; reason = 3
            elif age >= self.c['recovery_max_ticks']:
                self.mode = 0; reason = 4
            else:
                reason = 2
            if not self.mode:
                self.cool_until = self.tick + self.c['cooldown_ticks']
                self.reference = distance; self.last_progress = self.tick
        elif (self.tick >= self.cool_until and
              (distance <= self.c['approach_m'] or self.tick - self.last_progress >= self.c['stall_ticks']) and
              self.entries < self.c['max_entries'] and distance > self.c['near_goal_m']):
            self.mode = 1; self.entries += 1; reason = 1
            self.enter_tick = self.tick; self.entry_distance = distance
        return self.mode, reason


class Actor:
    def __init__(self, p, manifest):
        assert manifest['architecture'] == ARCH
        self.manifest = manifest
        self.p = p
        self.normal, self.recovery = [
            _SINGLE_FROZEN(dict(p, raw_sigma=manifest['raw_sigma']), manifest[k]['path'])
            for k in ['normal', 'recovery']]
        from t699_common import sha
        for name, q in [('normal', self.normal), ('recovery', self.recovery)]:
            assert sha(manifest[name]['path']) == manifest[name]['sha256']
            assert q.phash() == manifest[name]['policy_hash']
            q.requires_grad_(False)
        self.sample = False; self.rng = None
        self.reset_noise()

    def reset_noise(self):
        for q in [self.normal, self.recovery]:
            q.sample = False; q.rng = None; q.reset_noise()
        self.recovery_hidden = None
        self.gate = Gate(self.manifest['tree'])
        self.tape = []; self.tree_tape = []
        self.previous_raw = self.previous_location = None

    def phash(self):
        return digest(dict(architecture=ARCH, normal=self.normal.phash(),
                           recovery=self.recovery.phash(), tree=self.manifest['tree']))

    def step(self, x, hidden=None):
        global POLICY_STEP_CALLS
        assert not self.sample and x.shape == (1, 120) and x.dtype == torch.float32
        # These are original deployable input coordinates, not env state/goal queries.
        count = 100 * float(x[0, 119]); previous = int(round(count))
        assert abs(count - previous) < 1e-4
        distance = 10. * float(x[0, 48])
        mode, reason = self.gate.update(distance, previous)
        recovery_before = np.zeros(64) if self.recovery_hidden is None else self.recovery_hidden[0, 0].numpy().copy()
        POLICY_STEP_CALLS += 1
        normal_command, normal_loc, next_hidden, normal_extra = self.normal.step(x, hidden)
        POLICY_STEP_CALLS += 1
        recovery_command, recovery_loc, self.recovery_hidden, recovery_extra = self.recovery.step(x, self.recovery_hidden)
        chosen = self.recovery if mode else self.normal
        self.tape.append(copy.deepcopy(chosen.tape[-1]))
        g = self.gate
        self.tree_tape.append(dict(
            tree_mode=np.asarray(mode, np.uint8), tree_reason=np.asarray(reason, np.uint8),
            tree_entries=np.asarray(g.entries, np.uint8), tree_distance=np.asarray(distance, np.float64),
            tree_reference=np.asarray(g.reference, np.float64), tree_entry_distance=np.asarray(g.entry_distance, np.float64),
            tree_ticks=np.asarray([g.tick, g.last_progress, g.enter_tick, g.cool_until], np.int64),
            normal_hidden_after=next_hidden[0, 0].numpy().copy(),
            recovery_hidden_before=recovery_before,
            recovery_hidden_after=self.recovery_hidden[0, 0].numpy().copy(),
            normal_command=normal_command[0].numpy().copy(), recovery_command=recovery_command[0].numpy().copy(),
            normal_raw=self.normal.tape[-1]['raw_actions'].copy(), recovery_raw=self.recovery.tape[-1]['raw_actions'].copy(),
            normal_location=normal_loc[0].detach().numpy().copy(), recovery_location=recovery_loc[0].detach().numpy().copy()))
        self.previous_raw = chosen.previous_raw; self.previous_location = chosen.previous_location
        return (recovery_command if mode else normal_command), (recovery_loc if mode else normal_loc), next_hidden, (recovery_extra if mode else normal_extra)


def frozen(p, path):
    if not str(path).endswith('.json'):
        return _SINGLE_FROZEN(p, path)
    return Actor(p, json.loads(Path(path).read_text()))


def gate_contract():
    g = Gate(CONFIG); assert g.update(5., 0) == (0, 0)
    for _ in range(19): assert g.update(5., 100) == (0, 0)
    assert g.update(5., 100) == (1, 1)
    for _ in range(4): assert g.update(4.8, 100) == (1, 2)
    assert g.update(4.8, 100) == (0, 3)
    assert g.cool_until == 3500
    for _ in range(19): assert g.update(4.8, 100) == (0, 0)
    assert g.update(4.8, 100) == (1, 1)
    for _ in range(24): assert g.update(4.8, 100) == (1, 2)
    assert g.update(4.8, 100) == (0, 4)
    for _ in range(50): assert g.update(4.8, 100) == (0, 0)
    assert g.entries == 2
    early = Gate(CONFIG); assert early.update(1.9, 0) == (1, 1)
    assert early.tick == 0
    return dict(state='PASS',enter_stall=True,minimum_hold=True,progress_exit=True,
                maximum_hold=True,cooldown=True,entry_quota=True,uses_no_job_or_future=True)

"""Stage-only worker supervisor with physical-core preemption and an event ledger."""
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch

import t934_workers as team
from t934_workers import CPUS, end, fixed, guard, l, leases, pilot, topology

CORES = frozenset(range(8, 16))
CLOCK = time.monotonic_ns


def available_gib():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) / 2**20


def batch_plan(gib):
    if gib >= 18:
        return (range(16),)
    if gib >= 10:
        return (range(8), range(8, 16))
    return ()


def _pidfd(pid):
    # The pinned Python 3.10 environment has pidfd_send_signal but lacks os.pidfd_open.
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.pidfd_open(pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'pidfd_open')
    return fd


def _resources():
    """Use the existing metadata scope. Retain no paths, commands or research data."""
    isolation = fixed.base.resources.resource_isolation
    s = isolation.snapshot()
    affected = {}
    for group, rows, key in (
        ('phase', s['phase_snapshot']['phase_process_metadata_only'], 'stage_physical_overlap'),
        ('other', s['other_compute_metadata'], 'physical_overlap_cpus'),
    ):
        for row in rows:
            if not row[key]:
                continue
            pid = row['pid']
            ticks = row.get('startticks') or fixed.base.service.startticks(pid)
            # Log the affinity snapshot even if the owner exited before the stat read.
            ident = (pid, ticks)
            if ident not in affected:
                affected[ident] = dict(group=group, pid=pid, ticks=ticks, cpus=[])
            affected[ident]['cpus'] = sorted(set(affected[ident]['cpus']).union(row[key]))
    busy = {cpu % 16 for r in affected.values() for cpu in r['cpus']}
    assert busy <= CORES
    return CORES - busy, sorted(affected.values(), key=lambda r: r['pid'])


class Child:
    def __init__(self, proc, slot, stack):
        self.p = proc
        self.fd = _pidfd(proc.pid)
        stack.callback(os.close, self.fd)
        self.ticks = fixed.base.service.startticks(proc.pid)
        assert self.ticks and proc.poll() is None
        self.cpu = CPUS[slot]
        self.identity = dict(slot=slot, cpu=self.cpu, core=self.cpu % 16,
                             pid=proc.pid, ticks=self.ticks)
        self.stopped = None
        self.stop_seen = False

    def send(self, sig):
        # No PID-based signal fallback. The descriptor always denotes this direct child.
        if self.p.poll() is not None:
            return False
        assert fixed.base.service.startticks(self.p.pid) == self.ticks
        try:
            signal.pidfd_send_signal(self.fd, sig)
            return True
        except ProcessLookupError:
            return False

    def pause(self, log):
        if self.stopped is None and self.send(signal.SIGSTOP):
            self.stopped = CLOCK()
            self.stop_seen = False
            log('stop_sent', **self.identity, stop_ns=self.stopped)

    def reconcile(self, free, log):
        if self.stopped is None:
            return
        if self.p.poll() is not None:
            log('exit_during_stop', **self.identity, stop_ns=self.stopped)
            self.stopped = None
            return
        if not self.stop_seen:
            try:
                state = Path(f'/proc/{self.p.pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
            except FileNotFoundError:
                return
            if state not in ('T', 't'):
                return
            self.stop_seen = True
            log('stop_observed', **self.identity, stop_ns=self.stopped)
        if self.cpu % 16 in free and self.send(signal.SIGCONT):
            now = CLOCK()
            log('continue_sent', **self.identity, stop_ns=self.stopped, continue_ns=now,
                elapsed_ns=now-self.stopped)
            self.stopped = None


class Monitor:
    def __init__(self, work, stream):
        self.work, self.stream = work, stream
        self.samples = self.overlaps = self.pauses = self.resumes = 0
        self.maximum = 0.
        self.conflict = None
        self.last = []
        self.manager = 14
        self.started = fixed.base.service.startticks(os.getpid())

    def log(self, event, **details):
        self.pauses += int(event == 'stop_sent')
        self.resumes += int(event == 'continue_sent')
        self.stream.write(json.dumps(dict(event=event, ns=CLOCK(), wall_ns=time.time_ns(),
                                          **details), separators=(',', ':')) + '\n')
        self.stream.flush()

    def sample(self, children):
        assert os.sched_getaffinity(0) == {self.manager}
        start = CLOCK()
        free, owners = _resources()
        now = CLOCK()
        self.samples += 1
        self.maximum = max(self.maximum, (now-start)*1e-9)
        if free != CORES:
            self.overlaps += 1
            for child in children:
                if child.cpu % 16 not in free:
                    child.pause(self.log)
            if self.conflict is None:
                self.conflict = now
        if owners != self.last:
            self.log('overlap' if owners else 'clear', scan_ns=start, observed_ns=now,
                     affected_cores=sorted(CORES-free), owners=owners,
                     episode_start_ns=self.conflict, observed_span_ns=now-self.conflict)
            self.last = owners
            if not owners:
                self.conflict = None
        # Move the single-threaded monitor off a busy core. With no safe cores,
        # keep all Stage children stopped and poll only for resource availability.
        # Rotate the monitor every two seconds. Prefer an unoccupied SMT sibling
        # during half batches. No workload migrates outside the eight core pairs.
        target = 14 if 14 in free else min(free,default=self.manager)
        if children and free:
            live={x.cpu for x in children if x.p.poll() is None}
            choices=[p for p in CPUS if p%16 in free and p not in live]
            if not choices:choices=sorted(free)
            target=choices[(now//2000000000)%len(choices)]
        if target != self.manager:
            os.sched_setaffinity(0, {target})
            self.log('monitor_move', pid=os.getpid(), ticks=self.started,
                     previous=self.manager, cpu=target)
            self.manager = target
        with (self.work/'mask.new').open('x') as fp:
            fp.write(' '.join(map(str, [start, *sorted(free)])))
        os.replace(self.work/'mask.new', self.work/'mask.current')
        for child in children:
            child.reconcile(free, self.log)
        if (pilot.OUT/'STOP').exists() or time.monotonic()-pilot.start >= 1780:
            raise InterruptedError('Stage role stopped or exceeded time limit')
        if any(c.p.poll() not in (None, 0) for c in children):
            raise RuntimeError('Stage child failed')
        return free


def supervise(work, d, role, entry, count=16):
    assert count == 16 and end('zero') == end('verify')
    assert work == pilot.OUT/role and os.sched_getaffinity(0) == {14}
    topology()
    waves = []
    with (work/'ISOLATION.jsonl').open('x') as stream:
        monitor = Monitor(work, stream)
        monitor.log('monitor', pid=os.getpid(), ticks=monitor.started, role=role, cpu=14)
        batches = ()
        while not batches:
            if monitor.sample([]) == CORES:
                batches = batch_plan(available_gib())
            if not batches:
                time.sleep(.5)
        for slots in batches:
            with ExitStack() as stack:
                children, procs = [], []
                try:
                    while monitor.sample([]) != CORES or available_gib() < (18 if len(slots)==16 else 10):
                        time.sleep(.5)
                    waves.append(slots.start)
                    monitor.log('batch', slots=list(slots), mem_available_gib=available_gib())
                    for i in slots:
                        while monitor.sample(children) != CORES:
                            time.sleep(.05)
                        log = stack.enter_context((work/f'role{i}.log').open('xb'))
                        cmd = ['taskset', '-c', str(CPUS[i]), sys.executable, '-B', str(entry),
                               'worker', role, str(i)]
                        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
                        procs.append(proc)
                        child = Child(proc, i, stack)
                        children.append(child)
                        monitor.log('spawn', **child.identity)
                    while any(p.poll() is None for p in procs):
                        free = monitor.sample(children)
                        time.sleep(.003 if free else .25)
                    for child in children:
                        monitor.log('exit', **child.identity, code=child.p.returncode)
                    assert all(p.returncode == 0 for p in procs)
                except BaseException:
                    (pilot.OUT/'STOP').touch(exist_ok=True)
                    # An aborted monitor must not leave a stopped child behind. Popen
                    # objects here are exclusively our own direct, unreaped children.
                    for p in procs:
                        if p.poll() is None:
                            p.kill()
                    for p in procs:
                        p.wait()
                    raise
        while monitor.sample([]) != CORES:
            time.sleep(.25)
        monitor.log('complete', samples=monitor.samples, overlap_samples=monitor.overlaps)
    assert monitor.manager == 14
    l.write(work/'SAMPLING.json', dict(waves=waves, samples=monitor.samples, cpus=CPUS,
            overlap_samples=monitor.overlaps, max_seconds=monitor.maximum,
            pauses=monitor.pauses, resumes=monitor.resumes, ledger_sha256=fixed.sha(work/'ISOLATION.jsonl')))
    guard()
    return [end(f'{role}/slot{j}') for j in range(count)]


def worker(role, i, fn):
    mask = pilot.OUT/role/'mask.current'
    pid = os.getppid()

    def sample():
        request = CLOCK()
        while True:
            assert os.getppid() == pid and not (pilot.OUT/'STOP').exists()
            assert time.monotonic()-pilot.start < 1790
            try:
                start, *free = map(int, mask.read_text().split())
                if start >= request:
                    assert set(free) <= CORES
                    return set(free) | {c+16 for c in free}, {}
            except FileNotFoundError:
                pass
            time.sleep(.002)

    with patch.object(leases, 'resource_sample', sample):
        team.worker(role, i, fn)

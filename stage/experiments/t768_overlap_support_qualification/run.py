"""Unlaunched T768 finite-history qualification. No native/optimizer entry point.

Requires a separately approved, registered root and external systemd time limits.
Historical controllers and their expired authorizations are never invoked.
"""
from pathlib import Path
import argparse
import fcntl
import gzip
import hashlib
import io
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DOC = ROOT / 'stage/docs/overnight_20261130_1201'
ROOTOUT = ROOT / 'stage/runs/t768_overlap_support_qualification'
OUT = ROOTOUT / 'scientific'
ID = 'T768_OVERLAP_SUPPORT_QUALIFICATION'
MARGIN = 128 * 2**20


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def logical_used(path):
    return sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())


def service_state(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'MainPID',
                             '-p', 'ActiveState', '-p', 'InvocationID', '-p', 'MemoryMax',
                             '-p', 'MemorySwapMax', '-p', 'RuntimeMaxUSec'],
                            text=True, capture_output=True, check=True)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


class Contract:
    def __init__(self, mode, authorization):
        self.mode = mode
        self.started = time.monotonic()
        self.auth_path = Path(authorization).resolve()
        assert self.auth_path == DOC / 'AUTHORIZATION.json'
        self.auth = a = read(self.auth_path)
        assert a['id'] == ID and a['scope'] == 'finite_history_qualification_only'
        assert a['user_approved_new_audit_cap'] and a['user_approved_new_storage_caps']
        assert a['max_native'] == a['max_optimizer'] == a['max_backward'] == 0
        assert a['own_bytes'] == 16 * 2**20
        assert a['main_seconds'] == 2400 and a['audit_seconds'] == 1800
        assert a['total_audit_cap_seconds'] == 32000
        assert a['global_hard_bytes'] == 10 * 2**30 + 16 * 2**20
        assert a['admission_bytes'] == int(9.95 * 2**30) + 16 * 2**20
        registered = read(DOC / 'REGISTERED.json')
        assert registered['state'] == 'REGISTERED' and registered['authorization_sha256'] == sha(self.auth_path)
        assert registered['no_other_science_or_transport_active']
        assert len(registered['exited_previous_units']) >= 98
        assert OUT.is_dir() and not (OUT / f'{mode}_started.json').exists(), 'No repeat action'
        self.unit = a['units'][mode]
        s = service_state(self.unit)
        assert s['MainPID'] == str(os.getpid()) and s['ActiveState'] == 'active'
        assert s['InvocationID'] == os.environ.get('INVOCATION_ID')
        assert int(s['MemoryMax']) <= 8 * 2**30 and s['MemorySwapMax'] == '0'
        expected_time = a['main_seconds'] if mode == 'main' else a['audit_seconds']
        assert s['RuntimeMaxUSec'] == f'{expected_time // 60}min', s
        assert os.sched_getaffinity(0) == {15} and os.getpriority(os.PRIO_PROCESS, 0) == 19
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        for unit in registered['exited_previous_units']:
            previous = service_state(unit)
            assert previous['MainPID'] == '0' and previous['ActiveState'] in ('inactive', 'failed')
        if mode == 'audit':
            previous = service_state(a['units']['main'])
            assert previous['MainPID'] == '0' and previous['ActiveState'] in ('inactive', 'failed')
            assert ((OUT / 'main_failure.json').exists() or
                    read(OUT / 'main_summary.json')['state'] == 'QUALIFIED_PENDING_INDEPENDENT_AUDIT')
        assert a['registered_epoch'] < time.time() < a['absolute_learning_stop'] <= a['absolute_all_stop']
        assert time.time() + expected_time <= a['absolute_learning_stop'], 'Full action must fit before root stop'
        self.deadline = min(time.time() + expected_time, a['absolute_learning_stop']) - 15
        self.auth_sha = sha(self.auth_path)
        assert sha(a['input_manifest']['path']) == a['input_manifest']['sha256']
        self.inputs = read(a['input_manifest']['path'])
        assert str(HERE / 'run.py') in self.inputs
        assert str(HERE / 'numerics.py') in self.inputs
        assert str(ROOT / 'stage/runs/t699_matched_value/DATA.pt.gz') in self.inputs
        for path, entry in self.inputs.items():
            assert sha(path) == entry['sha256'], path
        resource_path = ROOT / 'stage/experiments/t698_cross_representation_success/t698_resources.py'
        assert str(resource_path) in self.inputs
        spec = importlib.util.spec_from_file_location('t768_process_metadata_resources', resource_path)
        self.resource_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.resource_module)
        save_new(OUT / f'{mode}_started.json', dict(pid=os.getpid(), unit=self.unit,
                 invocation=s['InvocationID'], startticks=Path('/proc/self/stat').read_text().split()[21],
                 authorization_sha256=self.auth_sha, epoch=time.time()))
        self.last_scan = float('-inf')
        self.guard()

    def guard(self, full=False):
        assert time.time() < self.deadline, 'Fixed action/root stop'
        if not full and time.monotonic() - self.last_scan < 5:
            return
        self.last_scan = time.monotonic()
        assert sha(self.auth_path) == self.auth_sha
        assert logical_used(ROOTOUT) < self.auth['own_bytes']
        total = logical_used(ROOT / 'stage/runs')
        assert total < self.auth['global_hard_bytes']
        assert total + MARGIN < self.auth['admission_bytes']
        assert shutil.disk_usage(ROOT).free > 40 * 2**30
        assert os.sched_getaffinity(0) == {15}
        # Only the inherited process/CPU metadata function is used. Never call
        # its GPU function or read any Phase research/model/result files.
        self.resource_module.resources()
        for path, entry in self.inputs.items():
            st = Path(path).stat()
            assert [st.st_size, st.st_mtime_ns] == entry['stat'], path
            if full:
                assert sha(path) == entry['sha256'], path


def action(mode, authorization):
    # No Actor import, checkpoint or trajectory load before contract admission.
    contract = Contract(mode, authorization)
    lock = (ROOT / 'stage/runs/.stage_writer.lock').open('a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.monotonic()
    expected_failure = read(OUT / 'main_failure.json') if mode == 'audit' and (OUT / 'main_failure.json').exists() else None
    try:
        sys.path.insert(0, str(ROOT / 'stage/experiments/t703_projected_local'))
        import t703_actor as A
        from numerics import basis, construct
        torch = A.torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        # Historical scientific imports set their own Stage mask. Restore the
        # narrower registered mask before cache/model work, then verify it.
        os.sched_setaffinity(0, {15})
        assert os.sched_getaffinity(0) == {15}
        assert not torch.cuda.is_initialized()
        # Any accidental expansion of scope fails before an integration/update.
        def forbidden(*args, **kwargs):
            raise AssertionError('T768 qualification forbids native/backward/optimizer')
        import mujoco
        mujoco.mj_step = forbidden
        mujoco.mj_step1 = forbidden
        mujoco.mj_step2 = forbidden
        torch.Tensor.backward = forbidden
        torch.optim.Adam.step = forbidden
        torch.optim.SGD.step = forbidden
        torch.optim.LBFGS.step = forbidden
        p = read(ROOT / 'stage/runs/t703_projected_local/protocol.json')
        d = torch.load(io.BytesIO(gzip.decompress((ROOT / 'stage/runs/t699_matched_value/DATA.pt.gz').read_bytes())),
                       map_location='cpu', weights_only=False)
        assert len(d['x'][d['groups'] < 403]) == 81956
        assert len(d['x'][d['groups'] >= 403]) == 1737
        reference = A.frozen(p, ROOT / 'stage/runs/t703_projected_local/fit/proj8.pt.gz')
        expected = read(ROOT / 'stage/runs/t703_projected_local/fit/summary.json')['finals']['proj8']['model']
        assert reference.phash() == expected['policy_hash']
        residual = d['commands'][d['groups'] >= 403] - d['mu'][d['groups'] >= 403]
        assert torch.equal(residual, d['y'][d['groups'] >= 403])
        assert torch.equal(residual, reference.projected_weights)
        projected = []
        for start in range(0, len(d['x']), 128):
            contract.guard()
            projected.append(A.project(d['x'][start:start + 128], reference.projection))
        z = torch.cat(projected)
        old, centers = z[d['groups'] < 403], z[d['groups'] >= 403]
        assert torch.equal(centers, reference.projected_centers)
        original = {k: v.clone() for k, v in reference.state_dict().items()}
        reports, hashes = [], []
        roles = ['live', 'shadow'] if mode == 'main' else ['independent']
        for role in roles:
            contract.guard()
            save_new(OUT / f'{role}_construction_started.json', dict(epoch=time.time(), kind='one_general_solve'))
            with torch.no_grad():
                radii, weights, report = construct(old, centers, residual, contract.guard)
                save_new(OUT / f'{role}_numerics.json', report)
                q = A.Actor(p, len(reference.compat_radii), 1737)
                q.load_state_dict(original)
                q.projected_radii.copy_(radii)
                q.projected_weights.copy_(weights)
                assert all(torch.equal(q.state_dict()[k], v) for k, v in original.items()
                           if k not in ('projected_radii', 'projected_weights'))
                assert torch.equal(basis(centers[:2], centers, radii.double()),
                                   A.P.basis(centers[:2], centers, radii.double()))
                # Identity of the *executed* float32 actions is the decisive gate.
                A.Old.Existing.verify_commands(p, q, contract.guard)
            report.update(policy_hash=q.phash(), state_hash=A.digest(q.state_dict()),
                          full403plus7_owncarry_commands_exact=True,
                          old_decisions=81956, source_decisions=1737,
                          new_backward=0, new_optimizer=0, new_native=0)
            reports.append(report); hashes.append(report['state_hash'])
            save_new(OUT / f'{role}_construction.json', report)
        assert len(set(hashes)) == 1
        assert expected_failure is None, 'Independent reconstruction unexpectedly passed the recorded failed gate'
        if mode == 'main':
            assert reports[0] == reports[1]
            # Full reconstructible retained model, rather than a delta-only backup.
            model = A.export(q, p, OUT / 'candidate.pt.gz')
            restored = A.frozen(p, model['path'])
            assert A.digest(restored.state_dict()) == hashes[0]
            state = 'QUALIFIED_PENDING_INDEPENDENT_AUDIT'
        else:
            main = read(OUT / 'main_summary.json')
            assert main['construction'] == reports[0]
            model = main['model']
            assert sha(model['path']) == model['sha256']
            restored = A.frozen(p, model['path'])
            assert A.digest(restored.state_dict()) == hashes[0]
            state = 'QUALIFIED_NO_NATIVE_ADMISSION'
        contract.guard(full=True)
        save_new(OUT / f'{mode}_summary.json', dict(state=state, model=model,
                 construction=reports[0], elapsed_seconds=time.monotonic() - started,
                 qualification_only=True, native_admitted=False))
    except BaseException as error:
        if expected_failure is not None and expected_failure.get('exception_type') == type(error).__name__ and expected_failure.get('exception_message') == str(error):
            contract.guard(full=True)
            save_new(OUT / 'audit_summary.json', dict(state='PASS_REPRODUCED_REJECTION',
                     rejected_candidate_not_admitted=True, exception_type=type(error).__name__,
                     exception_message=str(error), elapsed_seconds=time.monotonic() - started,
                     new_native=0, new_backward=0, new_optimizer=0))
            return
        save_new(OUT / f'{mode}_failure.json', dict(state='FAILED_NO_RETRY', error=traceback.format_exc(),
                 exception_type=type(error).__name__, exception_message=str(error),
                 elapsed_seconds=time.monotonic() - started, epoch=time.time()))
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['main', 'audit'])
    parser.add_argument('--authorization', type=Path, required=True)
    args = parser.parse_args()
    action(args.mode, args.authorization)

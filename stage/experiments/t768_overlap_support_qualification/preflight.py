"""Bounded real loader and causal synthetic-step admission, zero native/update."""
import importlib.util
import os
from pathlib import Path
import sys
import time
# Historical dependency modules own the generic name "run". Keep the new
# contract out of sys.modules['run'] before importing those scientific modules.
spec = importlib.util.spec_from_file_location('t768_preflight_contract', Path(__file__).with_name('run.py'))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
ROOT, DOC, OUT, HERE, sha, read, save_new = C.ROOT, C.DOC, C.OUT, C.HERE, C.sha, C.read, C.save_new


def main():
    started = time.monotonic()
    a = read(DOC / 'AUTHORIZATION.json')
    assert a['user_approved_new_storage_caps'] and a['user_approved_new_audit_cap']
    assert time.time() < a['preparation_stop']
    assert os.sched_getaffinity(0) == {15} and os.getpriority(os.PRIO_PROCESS, 0) == 19
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    entries = read(a['input_manifest']['path'])
    assert sha(a['input_manifest']['path']) == a['input_manifest']['sha256']
    for path, row in entries.items():
        assert time.time() < a['preparation_stop'] - 15
        st = Path(path).stat()
        assert [st.st_size, st.st_mtime_ns] == row['stat'], path
        assert sha(path) == row['sha256'], path
    spec = importlib.util.spec_from_file_location('t768_resource_preflight', ROOT / 'stage/experiments/t698_cross_representation_success/t698_resources.py')
    resource = importlib.util.module_from_spec(spec); spec.loader.exec_module(resource)
    resource.resources()
    sys.path.insert(0, str(ROOT / 'stage/experiments/t703_projected_local'))
    import t703_actor as A
    A.torch.set_num_threads(1); A.torch.use_deterministic_algorithms(True)
    os.sched_setaffinity(0, {15})
    assert os.sched_getaffinity(0) == {15}
    import mujoco
    def forbidden(*args, **kwargs):
        raise AssertionError('No native or update in qualification preflight')
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = forbidden
    A.torch.Tensor.backward = forbidden
    A.torch.optim.Adam.step = A.torch.optim.SGD.step = A.torch.optim.LBFGS.step = forbidden
    p = read(ROOT / 'stage/runs/t703_projected_local/protocol.json')
    model = read(ROOT / 'stage/runs/t703_projected_local/fit/summary.json')['finals']['proj8']['model']
    assert sha(model['path']) == model['sha256']
    q = A.frozen(p, model['path']); before = A.digest(q.state_dict())
    assert q.phash() == model['policy_hash'] and not A.torch.cuda.is_initialized()
    traces = []
    with A.torch.no_grad():
        for role in ['live_fixture', 'independent_fixture']:
            q.sample = False; q.rng = None; q.reset_noise(); h = None; rows = []
            for i in range(2):
                assert time.time() < a['preparation_stop'] - 15
                x = A.torch.zeros((1,120), dtype=A.torch.float64)
                command, mu, h, other = q.step(x,h)
                assert A.torch.isfinite(command).all() and A.torch.isfinite(h).all()
                rows.append(A.digest(dict(command=command, mu=mu, hidden=h)))
            traces.append(rows)
    q.reset_noise()
    assert traces[0] == traces[1] and A.digest(q.state_dict()) == before
    assert os.sched_getaffinity(0) == {15}
    save_new(DOC / 'PREFLIGHT_AFTER_AFFINITY_FIX.json', dict(state='PASS', epoch=time.time(),
             seconds=time.monotonic()-started, input_files=len(entries), SHA_stat_mismatches=0,
             real_baseline_loader_hash_exact=True, synthetic_baseline_forward=4,
             candidate_constructed=False, data_cache_loaded=False,
             no_native_entry_point=True, native=0, backward=0, optimizer=0,
             no_condition_or_scientific_gate_consumed=True))


if __name__ == '__main__':
    main()

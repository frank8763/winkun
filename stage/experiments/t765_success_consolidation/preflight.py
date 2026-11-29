"""One fixed preparation, including native cancellation before any physical step."""
import copy
import io
import multiprocessing as mp
import os
import time
import traceback
import t765_common as C
import t765_actor as A
import t765_native as N


def plan():
    C.guard(preparation=True)
    authorization = C.read(C.DOC / 'AUTHORIZATION.json')
    previous = C.read(C.ROOT / 'stage/experiments/t764_correlated_ppo/protocol.json')
    rows = C.read(C.ROOT / 'stage/runs/t764_correlated_ppo/rows.json')
    successful = [(index, row) for index, row in enumerate(rows[:16])
                  if row['success'] and not row['collision'] and not row['boundary']]
    assert [index for index, _ in successful] == [4, 8, 9, 12, 13]
    assert {row['task']['start_sector'] for _, row in successful} == {0, 2}
    records = []
    source_jobs = {}
    for index, row in successful:
        assert row['complete'] and row['actual_unforced'] and not row['administrative_censor']
        assert C.sha(row['path']) == row['sha256']
        assert C.sha(row['model_ref']['path']) == row['model_ref']['sha256']
        sector = row['task']['start_sector']
        if sector in source_jobs:
            assert row['task'] == source_jobs[sector]
        source_jobs[sector] = row['task']
        records.append(dict(row=index, path=row['path'], sha256=row['sha256'],
                            sector=sector, model_ref=row['model_ref']))
    jobs = [copy.deepcopy(source_jobs[sector]) for sector in sorted(source_jobs)]
    for job in jobs:
        job['id'] = f"T765_source_sector{job['start_sector']}"
    tests = copy.deepcopy(previous['test_jobs'])
    for job in tests:
        job['id'] = job['id'].replace('T764_test', 'T765_development')
    protocol = dict(
        id=authorization['id'], base_model=previous['base_model'],
        gamma_native=previous['gamma_native'], successful_records=records,
        source_jobs=jobs, test_jobs=tests, fit_steps=256, max_physics=800000,
        max_commands=20, max_bytes=authorization['reserved']['max_bytes'],
        absolute_learning_stop=authorization['absolute_learning_stop'],
        absolute_native_stop=authorization['absolute_native_stop'],
        absolute_all_stop=authorization['absolute_all_stop'],
        source_selection='all five safe T764 training records, fixed before fitting',
        target='recorded raw sampled actions', objective='equal-sector equal-episode squared action error',
        evaluation='two source starts and eight exposed development starts, deterministic, plus one exact repeat',
        storage=dict(record_max=386000, record_count=11),
        old403_measured=False, broad_map_generalization_measured=False,
        automatic_promotion=False)
    C.save(C.HERE / 'prepared.json', protocol)
    return protocol


def main():
    started = time.time()
    os.sched_setaffinity(0, {15})
    A.torch.set_num_threads(1)
    A.torch.use_deterministic_algorithms(True)
    protocol = C.runtime(plan())
    verified_decisions = 0
    bounds = []
    fields = set(N.Shared.FIELDS)
    for entry in protocol['successful_records']:
        with A.np.load(entry['path'], allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
        reference = A.Previous.frozen(protocol, entry['model_ref']['path'])
        A.Previous.features(reference, arrays)
        verified_decisions += len(arrays['states'])
        fixture = {name: A.np.zeros((642, *value.shape[1:]), dtype=value.dtype)
                   if name in fields else value.copy() for name, value in arrays.items()}
        buffer = io.BytesIO()
        A.np.savez(buffer, **fixture)
        assert buffer.tell() <= protocol['storage']['record_max']
        bounds.append(buffer.tell())
    packs = A.corpus(protocol)
    fresh = A.make(protocol)
    assert sum(parameter.numel() for parameter in fresh[0].ppo_head.parameters()) == 5986
    initial_loss = float(A.loss(fresh[0], packs).detach())
    assert initial_loss > 0
    floor = []
    for pack in packs:
        residual = pack['target'] - pack['base']
        floor.append(dict(sector=pack['sector'], decisions=len(residual),
                          bound_exceed_fraction=float((residual.abs() > .3).double().mean()),
                          irreducible_squared_error=float((residual - residual.clamp(-.3, .3)).square().mean())))
    C.save(C.DOC / 'SOURCE_QUALIFICATION.json', dict(
        state='PASS', records=protocol['successful_records'], sectors=[0, 2],
        original_policy_decisions_verified=verified_decisions,
        compact_record_maxima=bounds, initial_balanced_loss=initial_loss,
        residual_bound_diagnostics=floor, new_native=0, new_optimizer=0))

    generator = A.torch.Generator().manual_seed(20261129765)
    fixture_packs = [dict(features=A.torch.randn((9, 184), generator=generator, dtype=A.torch.float64)*.1,
                          base=A.torch.zeros((9, 2), dtype=A.torch.float64),
                          target=A.torch.linspace(-.2, .2, 18, dtype=A.torch.float64).reshape(9, 2),
                          sector=0)]
    objects = [A.make(protocol) for _ in range(3)]
    traces = []
    for role, obj in zip(['live', 'shadow', 'independent'], objects):
        def event(stage, step):
            C.guard(preparation=True)
            with (C.OUT / 'fit_calls.jsonl').open('a') as file:
                file.write(C.json.dumps(dict(role=role, phase='preparation', stage=stage, step=step))+'\n')
        traces.append(A.update(obj, fixture_packs, event, 2))
    assert traces[0] == traces[1] == traces[2]
    assert A.digest(A.state(objects[0])) == A.digest(A.state(objects[1])) == A.digest(A.state(objects[2]))
    A.export(objects[0], protocol, C.OUT / 'fixture.pt.gz', 2)
    initial = A.export(A.make(protocol), protocol, C.OUT / 'initial.pt.gz', 0)

    context = mp.get_context('spawn')
    counts, abort = context.RawArray('q', 2), context.Event()
    pipe, child_pipe = context.Pipe()
    worker_protocol = dict(protocol, worker_folder='worker_preflight',
                           native_stop_epoch=C.read(C.DOC / 'AUTHORIZATION.json')['preparation_stop'])
    worker = context.Process(target=N.worker, args=(child_pipe, worker_protocol, counts, abort))
    worker.start()
    child_pipe.close()
    try:
        assert pipe.poll(120)
        ready = pipe.recv()
        assert ready['state'] == 'READY', ready
        pipe.send(dict(job=protocol['source_jobs'][0], seed=None, model=initial['path'], cancel_probe=True))
        assert pipe.poll(60)
        result = pipe.recv()
        assert result['state'] == 'CANCEL_PASS' and sum(counts) == 0, result
    finally:
        try:
            pipe.send(None)
        except (BrokenPipeError, EOFError):
            pass
        worker.join(15)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        pipe.close()
    assert not worker.is_alive() and worker.exitcode == 0
    assert C.used(C.OUT / 'worker_preflight') <= 32768
    C.guard(preparation=True)
    C.save(C.DOC / 'PREFLIGHT.json', dict(
        state='PASS', epoch=time.time(), seconds=time.time()-started,
        initial=initial, synthetic_Actor_each=2, Value_each=0,
        live_shadow_independent_exact=True, actual_native=0,
        actual_worker_cancellation=True, worker_pid=worker.pid, worker_exited=True,
        source_qualification='SOURCE_QUALIFICATION.json'))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        C.save(C.DOC / 'PREPARATION_FAILURE.json', dict(
            state='FAILED', epoch=time.time(), error=traceback.format_exc(), native_launch=False))
        raise

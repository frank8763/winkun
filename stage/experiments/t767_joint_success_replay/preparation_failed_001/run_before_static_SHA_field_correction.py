"""One fixed supervised fit, deterministic native evaluation and independent audit."""
import fcntl
import io
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
import traceback
import t767_common as C


def safe(row):
    return bool(row['success'] and not row['collision'] and not row['boundary'])


def event(role):
    def record(stage, step):
        authorization = C.read(C.DOC / 'AUTHORIZATION.json')
        assert time.time() < authorization['absolute_learning_stop']
        if step % 16 == 0 and stage == 'BEFORE':
            C.guard()
        path = C.OUT / 'fit_calls.jsonl'
        assert path.stat().st_size < 150000
        with path.open('a') as file:
            file.write(C.json.dumps(dict(role=role, phase='formal', stage=stage, step=step))+'\n')
    return record


def learn():
    import t767_actor as A
    import t767_native as N
    os.sched_setaffinity(0, {15})
    A.torch.set_num_threads(1)
    A.torch.use_deterministic_algorithms(True)
    protocol = C.runtime(C.read(C.HERE / 'protocol.json'))
    C.guard(full=True)
    lock = (C.ROOT / 'stage/runs/.stage_writer.lock').open('a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    rows, live, shadow = [], None, None
    worker, pipe = None, None
    context = mp.get_context('spawn')
    counts, abort = context.RawArray('q', 2), context.Event()
    error = None
    fit_complete = False
    final = None

    def receive(timeout=300):
        began = time.time()
        while not pipe.poll(.1):
            C.guard()
            assert worker.is_alive() and time.time()-began < timeout
        value = pipe.recv()
        if isinstance(value, dict) and value.get('state') == 'FAILED':
            raise RuntimeError(value['error'])
        return value

    def request(job, exact_of=None):
        C.guard()
        assert len(rows) < 6 and sum(counts)+64112 <= protocol['max_physics']
        pipe.send(dict(job=job, model=final['path'], seed=None))
        arrays, row = receive()
        row.update(model_ref=final, exact_of=exact_of)
        buffer = io.BytesIO()
        A.np.savez(buffer, **arrays)
        if buffer.tell() > protocol['storage']['record_max']:
            assert buffer.tell() <= 430000
            with (C.OUT / 'parent_failure_record.npz').open('xb') as file:
                file.write(buffer.getvalue())
            raise AssertionError(('Structural record bound', buffer.tell()))
        path = C.OUT / f'episode_{len(rows):03d}.npz'
        with path.open('xb') as file:
            file.write(buffer.getvalue())
        row.update(path=str(path), sha128=C.sha(path), record_bytes=buffer.tell())
        rows.append(row)
        C.save(C.OUT / 'rows.json', rows)
        if exact_of is not None:
            previous = rows[exact_of]
            with A.np.load(previous['path'], allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays)
                assert all(saved[name].dtype == arrays[name].dtype and
                           saved[name].shape == arrays[name].shape and
                           saved[name].tobytes() == arrays[name].tobytes() for name in arrays)
            assert previous['full_payload_digest'] == row['full_payload_digest']
        C.save(C.OUT / 'progress.json', dict(
            state='EVALUATING', episodes=len(rows), physics=int(sum(counts)), Actor_each=128,
            Value_each=0, epoch=time.time()))
        return row

    try:
        packs = A.corpus(protocol)
        live, shadow = A.make(protocol), A.make(protocol)
        initial_loss = float(A.loss(live[0], packs).detach())
        C.save(C.OUT / 'progress.json', dict(state='FITTING', Actor_each=0, Value_each=0, epoch=time.time()))
        first = A.update(live, packs, event('live'), 128)
        second = A.update(shadow, packs, event('shadow'), 128)
        assert first == second and A.digest(A.state(live)) == A.digest(A.state(shadow))
        final = A.export(live, protocol, C.OUT / 'final.pt.gz', 128)
        fit_complete = True
        final_loss = float(A.loss(live[0], packs).detach())
        C.save(C.OUT / 'fit.json', dict(
            steps=128, initial_loss=initial_loss, final_loss=final_loss,
            relative_loss_reduction=1-final_loss/initial_loss,
            trace=first, final=final, live_shadow_exact=True))
        C.guard(full=True)
        pipe, child_pipe = context.Pipe()
        worker = context.Process(target=N.worker, args=(child_pipe, protocol, counts, abort))
        worker.start()
        child_pipe.close()
        C.save(C.OUT / 'worker_identity.json', dict(pid=worker.pid, epoch=time.time()))
        assert receive(120)['state'] == 'READY'
        source_rows = []
        for job in protocol['source_jobs']:
            request(job)
            source_rows.append(len(rows)-1)
        candidate = []
        for job in protocol['test_jobs']:
            request(job)
            candidate.append(len(rows)-1)
        request(protocol['test_jobs'][0], exact_of=candidate[0])
        old = [C.read(C.ROOT / 'stage/runs/t765_success_consolidation/rows.json')[i] for i in [2,4,5]]
        new = [rows[index] for index in candidate]
        for before, after in zip(old, new):
            for key in ['fullfield_start_pose','fullfield_goal_xy','start_sector','layout_id','circle_shift_x_m','case']:
                assert before['task'][key] == after['task'][key]
        paired = dict(source_rows=source_rows,source_safe=sum(safe(rows[i]) for i in source_rows),
            source_reproduction_gate=all(safe(rows[i]) for i in source_rows),
            candidate_rows=candidate,T765_rehearsed_safe=sum(map(safe,old)),T767_rehearsed_safe=sum(map(safe,new)),
            T767_collisions=sum(r['collision'] for r in new),T767_boundaries=sum(r['boundary'] for r in new),
            T767_timeouts=sum(r['timeout'] for r in new),joint_three_success_gate=all(map(safe,new)),
            gained_vs_T765=[b['job_id'] for a,b in zip(old,new) if not safe(a) and safe(b)],
            lost_vs_T765=[a['job_id'] for a,b in zip(old,new) if safe(a) and not safe(b)],
            exposed_rehearsal_and_source_starts=True,old403_measured=False,broad_map_generalization_measured=False,
            complete_eight_start_development_panel_measured=False,automatic_promotion=False)
        C.save(C.DOC / 'PAIRED_RESULTS.json', paired)
    except BaseException:
        error = traceback.format_exc()
        abort.set()
        C.save(C.OUT / 'failure.json', dict(error=error, epoch=time.time(), no_restart=True))
        retained = {final['joint_hash']: final} if final else {}
        failure_states = {}
        for role, obj in [('live', live), ('shadow', shadow)]:
            if obj is None:
                continue
            identity = A.digest(A.state(obj))
            if identity not in retained:
                retained[identity] = A.export(obj, protocol, C.OUT / f'failed_{role}.pt.gz', None)
            failure_states[role] = retained[identity]
        C.save(C.OUT / 'ACTUAL_FAILURE_STATES.json', failure_states)
    finally:
        if worker is not None:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            worker.join(15)
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
            if worker.is_alive():
                worker.kill()
                worker.join(3)
            pipe.close()
        C.save(C.OUT / 'summary.json', dict(
            state='FAILED' if error else 'COMPLETE', pid=os.getpid(),
            worker_pid=worker.pid if worker else None, worker_exited=worker is None or not worker.is_alive(),
            completed_records=len(rows), physics=int(sum(counts)), commands=len(rows)+4,
            formal_Actor_each=128 if fit_complete else None, formal_Value_each=0,
            error=error, seconds=time.time()-started))
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    assert error is None, error


def audit():
    import t767_actor as A
    import t767_native as N
    os.sched_setaffinity(0, {15})
    A.torch.set_num_threads(1)
    A.torch.use_deterministic_algorithms(True)
    protocol = C.runtime(C.read(C.HERE / 'protocol.json'))
    C.guard(full=True)
    summary = C.read(C.OUT / 'summary.json')
    assert summary['state'] == 'COMPLETE' and summary['worker_exited']
    for pid in [summary['pid'], summary['worker_pid']]:
        process = C.Path('/proc') / str(pid)
        if process.exists():
            assert 'stage-t767.service' not in (process / 'cgroup').read_text()
    fit = C.read(C.OUT / 'fit.json')
    independent = A.make(protocol)
    packs = A.corpus(protocol)
    trace = A.update(independent, packs, event('independent'), 128)
    assert trace == fit['trace']
    assert A.digest(A.state(independent)) == fit['final']['joint_hash']
    assert C.sha(fit['final']['path']) == fit['final']['sha128']
    assert A.checkpoint(fit['final']['path'])['joint_hash'] == fit['final']['joint_hash']
    rows = C.read(C.OUT / 'rows.json')
    assert len(rows) == 6
    for row in rows:
        C.guard()
        assert C.sha(row['path']) == row['sha128']
        with A.np.load(row['path'], allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
        N.inspect(protocol, arrays, row, row['model_ref']['path'])
    assert summary['physics'] == sum(row['physics'] for row in rows) <= 384672
    assert rows[-1]['exact_of'] == 2 and rows[-1]['full_payload_digest'] == rows[2]['full_payload_digest']
    C.guard(full=True)
    C.save(C.DOC / 'AUDIT.json', dict(
        state='PASS', epoch=time.time(), records=6, actual_exact_repeats=1,
        formal_Actor_each=128, preparation_Actor_each=2, Value_each=0,
        source_features_gradient_optimizer_states_exact=True,
        compact_native_arrays_actions_rewards_verified=True, new_native=0))



if __name__ == '__main__':
    {'learn': learn, 'audit': audit}[sys.argv[1]]()

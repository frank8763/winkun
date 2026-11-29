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
import t765_common as C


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
    import t765_actor as A
    import t765_native as N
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
        assert len(rows) < 11 and sum(counts)+64112 <= protocol['max_physics']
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
        row.update(path=str(path), sha256=C.sha(path), record_bytes=buffer.tell())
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
            state='EVALUATING', episodes=len(rows), physics=int(sum(counts)), Actor_each=256,
            Value_each=0, epoch=time.time()))
        return row

    try:
        packs = A.corpus(protocol)
        live, shadow = A.make(protocol), A.make(protocol)
        initial_loss = float(A.loss(live[0], packs).detach())
        C.save(C.OUT / 'progress.json', dict(state='FITTING', Actor_each=0, Value_each=0, epoch=time.time()))
        first = A.update(live, packs, event('live'), 256)
        second = A.update(shadow, packs, event('shadow'), 256)
        assert first == second and A.digest(A.state(live)) == A.digest(A.state(shadow))
        final = A.export(live, protocol, C.OUT / 'final.pt.gz', 256)
        fit_complete = True
        final_loss = float(A.loss(live[0], packs).detach())
        C.save(C.OUT / 'fit.json', dict(
            steps=256, initial_loss=initial_loss, final_loss=final_loss,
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
        old = C.read(C.ROOT / 'stage/runs/t763_native_ppo_acquisition/rows.json')[25:33]
        new = [rows[index] for index in candidate]
        for before, after in zip(old, new):
            for key in ['fullfield_start_pose', 'fullfield_goal_xy', 'start_sector', 'layout_id',
                        'circle_shift_x_m', 'case']:
                assert before['task'][key] == after['task'][key]
        lost = [before['job_id'] for before, after in zip(old, new) if safe(before) and not safe(after)]
        paired = dict(
            source_rows=source_rows, source_safe=sum(safe(rows[index]) for index in source_rows),
            source_reproduction_gate=all(safe(rows[index]) for index in source_rows),
            candidate_rows=candidate, T763_safe=sum(map(safe, old)), T765_safe=sum(map(safe, new)),
            T763_collisions=sum(row['collision'] for row in old),
            T765_collisions=sum(row['collision'] for row in new),
            T765_boundaries=sum(row['boundary'] for row in new),
            T765_timeouts=sum(row['timeout'] for row in new),
            safe_success_delta=sum(map(safe, new))-sum(map(safe, old)),
            collisions_avoided_delta=sum(row['collision'] for row in old)-sum(row['collision'] for row in new),
            gained_vs_T763=[after['job_id'] for before, after in zip(old, new) if not safe(before) and safe(after)],
            lost_vs_T763=lost,
            development_progress_gate=bool(sum(map(safe, new)) >= 3 and
                                           sum(row['collision'] for row in new) <= 4 and not lost),
            exposed_development_panel=True, old403_measured=False,
            broad_map_generalization_measured=False, automatic_promotion=False)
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
            formal_Actor_each=256 if fit_complete else None, formal_Value_each=0,
            error=error, seconds=time.time()-started))
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    assert error is None, error


def audit():
    import t765_actor as A
    import t765_native as N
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
            assert 'stage-t765.service' not in (process / 'cgroup').read_text()
    fit = C.read(C.OUT / 'fit.json')
    independent = A.make(protocol)
    packs = A.corpus(protocol)
    trace = A.update(independent, packs, event('independent'), 256)
    assert trace == fit['trace']
    assert A.digest(A.state(independent)) == fit['final']['joint_hash']
    assert C.sha(fit['final']['path']) == fit['final']['sha256']
    assert A.checkpoint(fit['final']['path'])['joint_hash'] == fit['final']['joint_hash']
    rows = C.read(C.OUT / 'rows.json')
    assert len(rows) == 11
    for row in rows:
        C.guard()
        assert C.sha(row['path']) == row['sha256']
        with A.np.load(row['path'], allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
        N.inspect(protocol, arrays, row, row['model_ref']['path'])
    assert summary['physics'] == sum(row['physics'] for row in rows) <= 800000
    assert rows[-1]['exact_of'] == 2 and rows[-1]['full_payload_digest'] == rows[2]['full_payload_digest']
    C.guard(full=True)
    C.save(C.DOC / 'AUDIT.json', dict(
        state='PASS', epoch=time.time(), records=11, actual_exact_repeats=1,
        formal_Actor_each=256, preparation_Actor_each=2, Value_each=0,
        source_features_gradient_optimizer_states_exact=True,
        compact_native_arrays_actions_rewards_verified=True, new_native=0))


def helper():
    os.sched_setaffinity(0, {15})
    while not (C.OUT / 'HELPER_STOP').exists():
        status = C.read(C.OUT / 'status.json') if (C.OUT / 'status.json').exists() else {}
        clear = True
        try:
            C.resources()
        except AssertionError as error:
            if not error.args or not isinstance(error.args[0], tuple) or not str(error.args[0][0]).startswith('Phase physical CPU overlap'):
                raise
            clear = False
        pid = status.get('child_pid')
        if pid:
            try:
                process = C.Path('/proc') / str(pid)
                assert '/stage-t765.service' in (process / 'cgroup').read_text()
                assert (process / 'stat').read_text().rsplit(')', 1)[1].split()[19] == status['start_ticks']
                assert os.getpgid(pid) == pid
                os.killpg(pid, signal.SIGCONT if clear else signal.SIGSTOP)
            except (FileNotFoundError, ProcessLookupError):
                pass
        time.sleep(.5)


def driver():
    os.sched_setaffinity(0, {15})
    C.guard(full=True)
    assert not (C.OUT / 'DRIVER_STARTED.json').exists()
    C.save(C.OUT / 'DRIVER_STARTED.json', dict(pid=os.getpid(), epoch=time.time()))
    helper_process = subprocess.Popen(['/usr/bin/python3', str(C.HERE / 'run.py'), 'helper'])
    entries, error = [], None
    try:
        for mode, seconds in [('learn', 4500), ('audit', 1200)]:
            C.guard(full=True)
            began = time.time()
            with (C.OUT / (mode + '.log')).open('xb') as log:
                child = subprocess.Popen([str(C.ROOT / 'run_stage.sh'), str(C.HERE / 'run.py'), mode],
                                         stdout=log, stderr=log, start_new_session=True)
                ticks = C.Path('/proc', str(child.pid), 'stat').read_text().rsplit(')', 1)[1].split()[19]
                C.save(C.OUT / 'status.json', dict(state='ACTIVE', mode=mode, child_pid=child.pid,
                                                  start_ticks=ticks, action_stop=began+seconds))
                try:
                    child.wait(timeout=seconds)
                    assert child.returncode == 0, (mode, child.returncode)
                finally:
                    if child.poll() is None:
                        for sig in [signal.SIGCONT, signal.SIGTERM]:
                            try:
                                os.killpg(child.pid, sig)
                            except ProcessLookupError:
                                pass
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                    entries.append(dict(mode=mode, pid=child.pid, returncode=child.returncode,
                                        seconds=time.time()-began))
                    C.save(C.OUT / 'execution_ledger.json', dict(
                        children=entries, preparation_upper_once=1200,
                        science_seconds_upper=1200+sum(row['seconds'] for row in entries if row['mode']=='learn'),
                        audit_seconds=sum(row['seconds'] for row in entries if row['mode']=='audit')))
        assert C.read(C.DOC / 'AUDIT.json')['state'] == 'PASS'
    except BaseException:
        error = traceback.format_exc()
        C.save(C.DOC / 'DRIVER_FAILURE.json', dict(error=error, epoch=time.time(), no_restart=True))
    finally:
        (C.OUT / 'HELPER_STOP').write_text('stop\n')
        helper_process.wait(timeout=15)
        C.save(C.OUT / 'SEALED.json', dict(
            state='FAILED' if error else 'COMPLETE', epoch=time.time(), driver_pid=os.getpid(),
            scientific_pids=[row['pid'] for row in entries], helper_pid=helper_process.pid,
            helper_stopped=helper_process.poll() is not None, error=error))
    assert error is None, error


if __name__ == '__main__':
    {'learn': learn, 'audit': audit, 'helper': helper, 'driver': driver}[sys.argv[1]]()

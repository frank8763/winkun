"""Fixed corpus/clone checks and a zero-native-step cancellation."""
import multiprocessing as mp
import os
import sys
import time
import traceback
import t767_common as C
import t767_actor as A
import t767_native as N


def main():
    started = time.time()
    os.sched_setaffinity(0, {15})
    A.torch.set_num_threads(1)
    A.torch.use_deterministic_algorithms(True)
    C.guard(preparation=True, full=True)
    p = C.runtime(C.read(C.HERE / 'protocol.json'))
    assert C.sha(p['initial_checkpoint']) == p['initial_checkpoint_sha256']
    sys.path.insert(0, str(C.ROOT / 'stage/experiments/t763_native_ppo_acquisition'))
    import t763_actor as Old
    source_decisions = 0
    for entry in p['deterministic_records']:
        assert C.sha(entry['path']) == entry['sha256']
        assert C.sha(entry['model_ref']['path']) == entry['model_ref']['sha256']
        with A.np.load(entry['path'], allow_pickle=False) as saved:
            arrays = {name:saved[name] for name in saved.files}
        builder = Old.frozen if entry['study'].startswith('t763') else A.frozen
        policy = builder(p, entry['model_ref']['path'])
        _, _, prediction = A.features(policy, arrays)
        assert A.np.array_equal(prediction.numpy(), arrays['raw_actions'])
        source_decisions += len(prediction)
    packs = A.corpus(p)
    current = A.make(p)
    assert current[0].phash() == A.frozen(p, p['initial_checkpoint']).phash()
    assert sum(t.numel() for t in current[0].ppo_head.parameters()) == 5986
    assert len(packs) == 3 and source_decisions == 1224
    with A.torch.no_grad():
        per_episode = [float(A.loss(current[0], [pack])) for pack in packs]
    # Native uses one-row arithmetic (verified exactly above); the batched loss
    # can differ by floating-point roundoff even at the inherited weights.
    assert per_episode[0] > 0 and max(per_episode[1:]) < 1e-28
    fixture = [dict(features=A.torch.linspace(-.1,.1,9*184,dtype=A.torch.float64).reshape(9,184),
                    base=A.torch.zeros((9,2),dtype=A.torch.float64),
                    target=A.torch.linspace(-.2,.2,18,dtype=A.torch.float64).reshape(9,2),sector=0)]
    objects = [A.make(p) for _ in range(3)]
    traces = []
    for role,obj in zip(['live','shadow','independent'],objects):
        def event(stage,step):
            C.guard(preparation=True)
            with (C.OUT/'fit_calls.jsonl').open('a') as file:
                file.write(C.json.dumps(dict(role=role,phase='preparation',stage=stage,step=step))+'\n')
        traces.append(A.update(obj,fixture,event,2))
    assert traces[0] == traces[1] == traces[2]
    assert A.digest(A.state(objects[0])) == A.digest(A.state(objects[1])) == A.digest(A.state(objects[2]))
    A.export(objects[0],p,C.OUT/'fixture.pt.gz',2)
    context=mp.get_context('spawn')
    counts,abort=context.RawArray('q',2),context.Event()
    pipe,child=context.Pipe()
    wp=dict(p,worker_folder='worker_preflight',native_stop_epoch=C.read(C.DOC/'AUTHORIZATION.json')['preparation_stop'])
    worker=context.Process(target=N.worker,args=(child,wp,counts,abort))
    worker.start();child.close()
    try:
        assert pipe.poll(90)
        ready=pipe.recv();assert ready['state']=='READY',ready
        pipe.send(dict(job=p['test_jobs'][0],seed=None,model=p['initial_checkpoint'],cancel_probe=True))
        assert pipe.poll(45)
        result=pipe.recv();assert result['state']=='CANCEL_PASS' and sum(counts)==0,result
    finally:
        try:pipe.send(None)
        except (OSError,EOFError):pass
        worker.join(10)
        if worker.is_alive():worker.terminate();worker.join(5)
        pipe.close()
    assert not worker.is_alive() and worker.exitcode==0
    C.guard(preparation=True,full=True)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',seconds=time.time()-started,
        source_records=3,source_decisions=source_decisions,source_models_actions_exact=True,
        inherited_T765_policy_exact=True,initial_per_episode_MSE=per_episode,
        preparation_Actor_each=2,live_shadow_independent_exact=True,
        actual_native_cancellation=True,native=0,worker_exited=True))


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(state='FAILED',epoch=time.time(),error=traceback.format_exc(),originals_preserved=True))
        raise

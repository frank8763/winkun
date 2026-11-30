"""One persistent canonical simulator per worker. The policy owns every command."""
import contextlib
import copy
import io
import os
import time
import traceback
import numpy as np
import t786_contract as C

worker = {}


def start(index, end, preflight=False):
    import t786_learner as L
    import t665_native as N
    N.G._real_affinity(0,{8+index})
    assert os.sched_getaffinity(0)=={8+index}
    owner=N.Base
    p=C.read(C.BASE)
    p['out']=str(C.OUT)
    owner.ACTIVE=p
    N.E.N.offline()
    N.E.set_out(p['out'])
    folder=C.OUT/('preflight' if preflight else f'worker{index}')
    folder.mkdir()
    def forbidden(*args, **kwargs):
        raise RuntimeError('Native workers cannot learn')
    L.torch.Tensor.backward=L.torch.optim.Adam.step=forbidden
    with (folder/'setup.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        module,native,create,wrapper,_=owner.C.consistent_reset.setup(N.F,folder/'native',p,owner.C.CANONICAL_SETUP)
    worker.update(module=module, original=copy.deepcopy(module.ACTIVE), native=native, create=create,
                  wrapper=wrapper, folder=folder, end=end, owner=owner, index=index, actor=L.make_actor(),
                  contract=C.read(C.DOC/'INPUT_CONTRACT.json'))
    return os.getpid()


def collect(number, weights, cancel=False):
    import t786_learner as L
    w=worker
    name,seed=C.requests()[number]
    job=w['contract']['tasks'][name]['job']
    q=w['actor']
    L.set_adapters(q,weights)
    q.sample=seed is not None
    q.rng=np.random.default_rng(seed) if q.sample else None
    w['module'].ACTIVE=copy.deepcopy(w['original'])
    w['module'].ACTIVE['circle_shift_x_m']=job.get('circle_shift_x_m', w['original']['circle_shift_x_m'])
    maxima=[]
    current_max=0.
    charged=0
    session=None
    class Cancel(Exception):
        pass
    def guard(physical=False):
        if time.time()>=w['end']:
            raise TimeoutError('Native action stop')
        if physical and cancel:
            raise Cancel()
    def charge():
        nonlocal charged,current_max
        charged+=1
        current_max=max(current_max,float(np.abs(session.env.data.qpos[:2]).max()))
        assert charged<=job['case']['step_cap']
    try:
        session=w['owner'].Session(job,w['native'],w['create'],w['wrapper'],guard,charge,q)
        if cancel:
            try:
                session.step()
            except Cancel:
                assert session.steps==charged==0 and not session.rows
                return 'ZERO_STEP_PASS'
            raise AssertionError('Cancellation failed')
        while not session.done():
            current_max=float(np.abs(session.env.data.qpos[:2]).max())
            session.step()
            maxima.append(current_max)
        a=session.arrays()
        assert not any(session.owner) and np.array_equal(a['next_states'][:-1],a['states'][1:])
        assert a['stochastic'].all() if q.sample else not a['stochastic'].any()
        assert session.result()['complete'] and session.steps==charged==int(a['native_counts'].sum())
        compact=dict(task=np.array(name),seed=np.int64(-1 if seed is None else seed),policy=np.array(q.phash()),
                     states=a['states'],raw=a['raw_actions'],location=a['locations'],actions=a['actions'],
                     flags=a['end_flags'],counts=a['native_counts'],poses=a['poses'],last_pose=a['next_poses'][-1],
                     hold_sha256=np.asarray(session.digests),initial=session.initial,final=a['final_native_integration'],
                     goal=session.goal,scene=np.array(session.scene),max_abs_xy=np.array(maxima))
        buf=io.BytesIO()
        np.savez(buf,**compact)
        assert buf.tell()<=C.SLOT
        with (C.OUT/f'episode_{number:02d}.npz').open('xb') as f:
            f.write(buf.getbuffer())
        return charged
    except BaseException:
        folder=w['folder']
        (folder/'failure.txt').write_text(traceback.format_exc())
        if session is not None:
            np.savez(folder/'partial.npz', states=np.asarray([r[0] for r in session.rows]),
                     actions=np.asarray([r[1] for r in session.rows]), hold=np.asarray(session.digests),
                     steps=np.int64(charged), integration=w['owner'].E.N.K.R.integration(session.env),
                     max_abs_xy=np.array(maxima+[current_max]), packet=session.packet())
        raise
    finally:
        if session is not None:
            session.close()


def close():
    worker['wrapper'].close()
    return os.getpid()

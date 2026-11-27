"""Only previously untested fullfield factory cancellations; zero physics."""
from pathlib import Path
import importlib.util, os, sys, time, traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
s=importlib.util.spec_from_file_location('t754_fullfield_factory_finish',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t754_runtime as R
import t754_native as N


def main():
    bound=C.read(C.DOC/'PREPARATION_UNEXECUTED_BOUND.json');assert time.time()<bound['absolute_preparation_stop']
    C.unit_stopped('stage-t754-preflight-finish.service');C.previous()
    N.Base.G._real_affinity(0,{15});p=C.read(C.OUT/'prepared.json')
    folder=C.OUT/'fullfield_factory_preflight';folder.mkdir()
    wp=dict(p,out=str(folder),native_stop_epoch=bound['absolute_preparation_stop'],max_physics=1000,worker_log_bytes=4096)
    ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',8);abort=ctx.Event();a,b=ctx.Pipe()
    worker=ctx.Process(target=N.worker,args=(b,0,wp,counts,abort));worker.start();b.close()
    try:
        assert a.poll(20) and a.recv()['state']=='READY';assert os.sched_getaffinity(worker.pid)=={8}
        job=next(j for j in p['jobs'][410:] if not j['t754_no_baseline_gate'])
        for model in p['models'].values():
            a.send(dict(model=model['path'],job=job,seed=None,query=False,cancel_probe=True))
            assert a.poll(10) and a.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        a.send(None);worker.join(5);assert worker.exitcode==0
    finally:
        if worker.is_alive():worker.terminate();worker.join(5)
        a.close()
    assert time.time()<bound['absolute_preparation_stop']
    C.save(C.DOC/'FULLFIELD_FACTORY_PREFLIGHT.json',dict(state='PASS',actual_fullfield_reset_native_scene_goal_packet_bound=True,
        both_models_cancelled_before_native_step=True,worker_pid=worker.pid,worker_true_exit=True,physics=0,optimizer=0,
        additional_management_commands=4,epoch=time.time()))


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FULLFIELD_FACTORY_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time()));raise

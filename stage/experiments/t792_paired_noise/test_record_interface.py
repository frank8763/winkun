"""Exercise the actual collector against Session's ownership API, zero physics."""
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import sys
import tempfile
import subprocess

spec = importlib.util.spec_from_file_location('t792_collector_under_test', Path(__file__).with_name('run.py'))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test():
    source = M.P.inputs()['seeds'][0]
    a = M.load(M.P.checked(source['original']))
    a['next_states']=np.concatenate((a['states'][1:],a['last_next_state'].reshape(1,120)),axis=0)
    sys.path.insert(0,str(M.P.HERE.parent/'t665_remaining_verification'))
    import t665_native as Backend
    real_arrays = Backend.Base.Session.arrays
    names = real_arrays.__globals__['NAMES']
    integration = real_arrays.__globals__['K'].R.integration
    real_arrays.__globals__['K'].R.integration=lambda env:a['final_native_integration'].copy()
    actor = M.L.make_actor()
    class Session:
        def __init__(self, job, native, create, wrapper, guard, charge, q):
            self.charge=charge; self.i=0; self.steps=0
            self.env=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(7)))
            self.owner=[0]*len(a['states']); self.digests=[]
            self.cap=23334
            self.initial=a['initial_native_integration'].copy()
            self.goal=a['task_goal_xy'].copy();self.scene=bytes(a['scene_sha256']).hex()
            self._result=dict(complete=True,collision=True,success=False,timeout=False,
                administrative_censor=False,physics_steps=int(a['native_counts'].sum()),
                remaining_m=float(np.linalg.norm(a['next_poses'][-1,:2]-a['task_goal_xy'])),terminal_contacts=[])
            self.rows=[tuple(a[k][i] for k in names) for i in range(len(a['states']))]
            self.hist=[tuple(a[k][i] for k in ('history_poses','history_goals','history_times')) for i in range(len(a['states']))]
            self.w=SimpleNamespace(get=lambda env:tuple(a[k][-1] for k in ('history_poses','history_goals','history_times')))
            self.hb=a['hidden_before'];self.ha=[a['last_hidden_after']]
            self.proposal=[{k:a[k][i] for k in ('innovations','raw_actions','atom','locations','logp','stochastic')} for i in range(len(a['states']))]
        def done(self):
            return self.i==len(a['counts'] if 'counts' in a else a['native_counts'])
        def step(self):
            n=int(a['native_counts'][self.i])
            self.env.data.qpos[:2]=np.maximum(np.abs(a['poses'][self.i,:2]),np.abs(a['next_poses'][self.i,:2]))
            for _ in range(n):self.charge()
            self.digests.append(a['hold_sha256'][self.i])
            self.steps+=n;self.i+=1
        def arrays(self):
            actual=real_arrays(self)
            assert set(actual).isdisjoint(('ownership','task_goal_xy','scene_sha256','hold_sha256'))
            return actual
        def result(self):return self._result
        def close(self):pass
    M.Native.worker=dict(actor=actor,module=SimpleNamespace(ACTIVE={}),original={},
                        contract=dict(tasks={M.P.TASK:dict(job={})}),
                        owner=SimpleNamespace(Session=Session),native=None,create=None,wrapper=None)
    M.L.set_adapters=lambda *args:None
    with tempfile.TemporaryDirectory(prefix='t792_record_fixture_') as folder:
        M.P.OUT=Path(folder)
        try:result=M.collect(0,source['seed'],{},time.time()+30)
        finally:real_arrays.__globals__['K'].R.integration=integration
        blob=(Path(folder)/'episode_00.npz').read_bytes()
        audit=subprocess.run([str(M.P.ROOT/'run_stage.sh'),str(M.P.HERE/'record_audit.py')],
            input=blob,capture_output=True,check=False)
        assert audit.returncode==0,audit.stderr.decode()
        assert b'CAUSAL_COMMAND_NOISE_CARRY_PASS' in audit.stdout
    assert np.array_equal(result['states'],a['states']) and np.array_equal(result['actions'],a['actions'])
    assert np.array_equal(result['hold_sha256'],a['hold_sha256'])
    assert np.array_equal(result['initial'],a['initial_native_integration']) and np.array_equal(result['goal'],a['task_goal_xy'])
    assert result['scene'].item()==bytes(a['scene_sha256']).hex()
    print('PASS: actual collect() with REAL Session.arrays() and real key set; all metadata owners checked; fake steps only, native=0')


if __name__=='__main__':test()

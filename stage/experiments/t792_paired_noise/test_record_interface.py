"""Exercise the actual collector against Session's ownership API, zero physics."""
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np

spec = importlib.util.spec_from_file_location('t792_collector_under_test', Path(__file__).with_name('run.py'))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


class MemoryFile(io.BytesIO):
    def open(self, mode):
        return self
    def close(self):
        pass


class Output:
    def __truediv__(self, name):
        return MemoryFile()


def test():
    source = M.P.inputs()['seeds'][0]
    a = M.load(M.P.checked(source['original']))
    # The live Session stores ownership in session.owner; arrays has no such key.
    a.pop('ownership')
    actor = SimpleNamespace(phash=lambda:'synthetic-interface-fixture')
    class Session:
        def __init__(self, job, native, create, wrapper, guard, charge, q):
            self.charge=charge; self.i=0; self.steps=0
            self.env=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(7)))
            self.owner=[0]*len(a['states']); self.rows=[]; self.digests=[]
        def done(self):
            return self.i==len(a['counts'] if 'counts' in a else a['native_counts'])
        def step(self):
            n=int(a['native_counts'][self.i])
            for _ in range(n):self.charge()
            self.steps+=n;self.i+=1
        def arrays(self):return a
        def result(self):return dict(complete=True)
        def close(self):pass
    M.Native.worker=dict(actor=actor,module=SimpleNamespace(ACTIVE={}),original={},
                        contract=dict(tasks={M.P.TASK:dict(job={})}),
                        owner=SimpleNamespace(Session=Session),native=None,create=None,wrapper=None)
    M.L.set_adapters=lambda *args:None
    M.P.OUT=Output()
    result=M.collect(0,source['seed'],{},time.time()+30)
    assert np.array_equal(result['states'],a['states']) and np.array_equal(result['actions'],a['actions'])
    print('PASS: actual collect() accepts live session.owner without arrays[ownership]; fake steps only, native=0')


if __name__=='__main__':test()

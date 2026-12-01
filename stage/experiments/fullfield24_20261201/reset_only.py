"""Two disjoint workers verify all 24 initial states and cancel before physics."""
from pathlib import Path
import json
import os
import sys
import time

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'stage/experiments/t792_paired_noise'))
pin = os.sched_setaffinity
import fixed_batch_gate as base

P = base.P
doc = root/'stage/docs/night_20261201_1202'
out = P.RUNS/'t792_fullfield_zero_reset'
cpu = int(sys.argv[1])
assert cpu in (8, 10) and 'stage-field-zero-' + str(cpu) in Path('/proc/self/cgroup').read_text()
manifest = doc/'FULLFIELD24_INPUTS.json'
assert P.sha(manifest.read_bytes()) == '84927273ce184ca6def7e24ed16764226dcf3caf6ccd0fe8f3654951fadf69ef'
selected = [x for x in P.read(manifest)['jobs'] if x['new_worker_cpu']==cpu]
assert len(selected)==12 and len({x['task'] for x in selected})==12
logic = base.R.load_logic()
logic.C.OUT, logic.C.DOC = out, doc/'zero_reset'
end = time.time()+60
base.Parent.Resources.require_available()
logic.Native.start(cpu-8, end)
try:
    def affinity():
        base.Parent.Resources.require_available()
        for tid in Path('/proc/self/task').iterdir():
            assert os.sched_getaffinity(int(tid.name)) == {cpu}
    for tid in Path('/proc/self/task').iterdir():
        pin(int(tid.name), {cpu})
    affinity()
    P.save(out/f'ready{cpu}.json',dict(pid=os.getpid(),cpu=cpu,monotonic=time.monotonic()))
    while not (out/f'ready{18-cpu}.json').exists():
        affinity()
        assert time.time()<end
        time.sleep(.05)
    worker = logic.Native.worker
    actor = worker['actor']
    rows = []
    for item in selected:
        job = dict(item['source_job'],initial_contract=item['initial'])
        assert job['id']==item['task'] and job['id'].startswith('t502_field_sector')
        assert base.panel.collect(logic,actor,job['id'],job,0,end,cancel=True,
                                  check_resources=affinity) == 'ZERO_STEP_PASS'
        affinity()
        rows.append(dict(task=job['id'],initial=item['initial'],physics=0))
    P.save(out/f'worker{cpu}_receipt.json',dict(cpu=cpu,pid=os.getpid(),rows=rows,finished_monotonic=time.monotonic()))
finally:
    assert logic.Native.close()==os.getpid()

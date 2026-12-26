"""16 Stage threads on 8 reserved physical cores. Preserve original per-process guard."""
import os,sys,time,subprocess
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import t917_learn as l
from t917_learn import pilot,leases,guard,read,fixed,end
CPUS=tuple(range(8,16))+tuple(range(24,32))
def topology():
    for cpu in CPUS:
        root=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        assert (root/'thread_siblings_list').read_text().strip()==f'{cpu%16},{cpu%16+16}'
    return list(CPUS)
def supervise(work,d,role,entry,count=16):
    assert end('zero')==end('verify') and count in (8,16)
    topology();guard();procs=[]
    while not set(range(8,16))<=leases.resource_sample()[0]:
        assert time.monotonic()-pilot.start<1200;time.sleep(.5)
    with ExitStack() as stack:
        try:
            for i,cpu in enumerate(CPUS[:count]):
                log=stack.enter_context((work/f'role{i}.log').open('xb'))
                procs.append(subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',str(entry),'worker',role,str(i)],stdout=log,stderr=log))
            while any(p.poll() is None for p in procs):
                if time.monotonic()-pilot.start>1790 or any(p.poll() not in (None,0) for p in procs):
                    (pilot.OUT/'STOP').touch(exist_ok=True)
                time.sleep(.4)
        finally:codes=[p.wait() for p in procs]
    assert not any(codes),codes
    guard();return [end(f'{role}/slot{j}') for j in range(count)]
def worker(role,i,fn):
    topology()
    with patch.object(leases,'STAGE_CPUS',CPUS):
        pilot.CPU=CPUS[i];guard()
        parent=read(pilot.OUT/role/'START.json')
        assert parent['pid']==os.getppid() and fixed.base.service.startticks(parent['pid'])==parent['ticks']
        assert parent['auth']==fixed.sha(pilot.AUTH)
        work=pilot.OUT/role/f'slot{i}'
        l.record(work,lambda:fn(work,read(pilot.AUTH),role,i))

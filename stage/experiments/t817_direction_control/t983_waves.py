"""Coalesce simultaneous Stage CPU checks. Workers never accept a cached pre-request sample."""
import t934_workers as team
from t934_workers import *
def supervise(work,d,role,entry,count=16):
    assert end('zero')==end('verify') and count==16
    topology();guard();procs=[]
    while not set(range(8,16))<=leases.resource_sample()[0]:
        assert time.monotonic()-pilot.start<1200;time.sleep(.5)
    calls=0;paused=0;max_elapsed=0.
    waves=[]
    for offset in (0,8):
        procs=[]
        while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<10*2**20 or len(leases.resource_sample()[0])<8:
            guard()
            assert time.monotonic()-pilot.start<1200
            time.sleep(1.)
        waves.append(offset)
        with ExitStack() as stack:
            try:
                for i in range(offset,offset+8):
                    cpu=CPUS[i]
                    log=stack.enter_context((work/f'role{i}.log').open('xb'))
                    procs.append(subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',str(entry),'worker',role,str(i)],stdout=log,stderr=log))
                while any(p.poll() is None for p in procs):
                    if time.monotonic()-pilot.start>1790 or any(p.poll() not in (None,0) for p in procs):
                        (pilot.OUT/'STOP').touch(exist_ok=True)
                    assert os.sched_getaffinity(0)=={14}
                    start=time.monotonic_ns()
                    free,_=leases.resource_sample()
                    assert free<=set(range(8,16))
                    calls+=1;paused+=int(len(free)<8)
                    max_elapsed=max(max_elapsed,(time.monotonic_ns()-start)*1.e-9)
                    with (work/'mask.new').open('x') as fp:fp.write(' '.join(map(str,[start,*sorted(free)])))
                    os.replace(work/'mask.new',work/'mask.current')
                    time.sleep(.003)
            except BaseException:
                (pilot.OUT/'STOP').touch(exist_ok=True);raise
            finally:codes=[p.wait() for p in procs]
        assert not any(codes),codes
    l.write(work/'SAMPLING.json',dict(waves=waves,samples=calls,overlap_samples=paused,max_seconds=max_elapsed,cpus=CPUS))
    assert not any(codes),codes
    guard();return [end(f'{role}/slot{j}') for j in range(16)]

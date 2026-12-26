"""Coalesce simultaneous Stage CPU checks. Workers never accept a cached pre-request sample."""
import t934_workers as team
from t934_workers import *
def supervise(work,d,role,entry,count=16):
    assert end('zero')==end('verify') and count==16
    topology();guard();procs=[]
    while not set(range(8,16))<=leases.resource_sample()[0]:
        assert time.monotonic()-pilot.start<1200;time.sleep(.5)
    calls=0;paused=0;max_elapsed=0.
    with ExitStack() as stack:
        try:
            for i,cpu in enumerate(CPUS):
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
    l.write(work/'SAMPLING.json',dict(samples=calls,overlap_samples=paused,max_seconds=max_elapsed,cpus=CPUS))
    assert not any(codes),codes
    guard();return [end(f'{role}/slot{j}') for j in range(16)]
def worker(role,i,fn):
    mask=pilot.OUT/role/'mask.current'
    pid=os.getppid()
    def sample():
        request=time.monotonic_ns()
        while True:
            assert os.getppid()==pid and not (pilot.OUT/'STOP').exists()
            assert (time.monotonic_ns()-request)<30_000_000_000
            try:
                start,*free=map(int,mask.read_text().split())
                if start>=request:
                    assert set(free)<=set(range(8,16))
                    return set(free)|{c+16 for c in free},{}
            except FileNotFoundError:pass
            time.sleep(.002)
    with patch.object(leases,'resource_sample',sample):team.worker(role,i,fn)

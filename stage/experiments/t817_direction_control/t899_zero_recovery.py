"""One zero-integration pass over the 48 MIT transfer cards, supervised by Stage lease."""
import t899_mit as t
import os,sys,fcntl,time
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
b=t.base
f=t.fixed
def main():
    work=b.BASE/"t899_mit_reset_recovery"
    cpu=14
    with ExitStack() as stack:
        lock=stack.enter_context((f.RUNS/".stage_writer.lock").open("a+b"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)=={cpu} and cpu in t.leases.resource_sample()[0]
        with patch.object(b,"dump",lambda p,d:cards.update(d)):
            cards={}
            t.prepare()
        work.mkdir()
        b.dump(work/"INPUT_CONTRACT.json",dict(tasks={}))
        b.dump(work/"START.json",dict(pid=os.getpid(),startticks=f.base.service.startticks(os.getpid()),steps=0,limit=48))
        sys.path.insert(0,str(b.ref.GEOMETRY.parent))
        sys.argv[:]=[str(t.ENTRY),"worker",work.name,"14"]
        (work/"LEASE_14.u8").write_bytes(bytes([cpu]))
        t.core.rr.folder=lambda n:work
        C,L,N,_=t.core.rr.live_bind(stack,cpu)
        C.OUT=C.DOC=work
        f.base.frozen_native_setup.install(None)
        N.start(cpu-8,time.time()+120)
        stack.callback(N.close)
        import mujoco
        checks={}
        waited=0.
        def guard(*a,**kw):
            nonlocal waited
            while cpu not in t.leases.resource_sample()[0]:
                assert waited<120
                time.sleep(.25)
                waited+=.25
        with patch.object(b.ref,"motion_xy",t.xy):
            for key,card in cards["cards"].items():
                guard()
                s,v=t.opened(cards,key,N.worker,guard,work)
                try:
                    post=b.ref.MovingCylinder(s.env,card["motion"],mujoco)
                    t.checks(post)
                    b.equal(b.ref.exposure(post)[0],s.packet()[:48])
                    assert not s.steps and not s.env.data.time
                    if key.endswith("_scaled"):
                        assert v==checks[key.replace("_scaled","_source")]
                    checks[key]=v
                    print(key,flush=True)
                finally:s.close()
        b.dump(work/"RESULT.json",dict(steps=0,checks=checks,source=f.sha(t.ENTRY),protocol=f.sha(t.PROTOCOL)))
if __name__=="__main__":
    main()

"""One zero-integration pass over the 12 new D and E cards, supervised by Stage lease."""
import t899_mit as t
import t902_factor as fac
import os,sys,fcntl,time
from contextlib import ExitStack
from unittest.mock import patch
b=t.base
f=t.fixed
def main():
    work=fac.PROOF.parent
    prior=t.read(fac.FAILED/"START.json")
    assert f.base.service.startticks(prior["pid"])!=prior["startticks"]
    assert not (fac.FAILED/"RESULT.json").exists()
    assert os.environ["GALLIUM_DRIVER"]=="llvmpipe" and os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1"
    assert os.environ["EGL_PLATFORM"]=="surfaceless" and not os.environ["CUDA_VISIBLE_DEVICES"]
    cpu=14
    with ExitStack() as stack:
        lock=stack.enter_context((f.RUNS/".stage_writer.lock").open("a+b"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)=={cpu} and cpu in t.leases.resource_sample()[0]
        cards=fac.build()
        assert len(cards["cards"])==12 and cpu in t.leases.resource_sample()[0]
        work.mkdir()
        b.dump(work/"INPUT_CONTRACT.json",dict(tasks={}))
        b.dump(work/"START.json",dict(pid=os.getpid(),startticks=f.base.service.startticks(os.getpid()),steps=0,limit=12))
        sys.path.insert(0,str(b.ref.GEOMETRY.parent))
        sys.argv[:]=[str(fac.ENTRY),"worker",work.name,str(cpu)]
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
        guard()
        assert len(checks)==12 and all(v["native_steps"]==0 for v in checks.values())
        b.dump(work/"RESULT.json",dict(steps=0,checks=checks,source=f.sha(fac.ENTRY),protocol=f.sha(fac.a.PROTOCOL),cards=cards["cards"]))
if __name__=="__main__":
    main()

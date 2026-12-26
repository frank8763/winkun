"""Use MIT's RVOPolicy and its own RVO2 submodule on T906's eight cases."""
import os,sys,types,zipfile,traceback,fcntl,time
from pathlib import Path
import numpy as np
import t911_build as build
import t906_author as a
import t905_panel as t
import t899_mit as mit
from t905_panel import fixed,base,read,write,leases
HERE=Path(__file__).resolve()
PROTO=build.DOC
WHL=a.WHL
PRIOR=a.PRIOR
OUT=fixed.RUNS/'t911_rvo'
AUTH=base.DOC/'T911_RVO_AUTHORIZATION.json'
RUN=base.DOC/'T911_RVO_EXECUTION.json'
BINARY=fixed.ROOT/read(build.ROOT/'END.json')['binary']
NET_SHA=fixed.sha(BINARY)
actions=a.actions
assert __debug__

def bootstrap():
    t.check_receipt(build.ROOT/'LOCAL_READBACK.json')
    sys.path.insert(0,str(build.ROOT))
    import rvo2
    assert Path(rvo2.__file__).resolve()==BINARY and hasattr(rvo2.PyRVOSimulator,'setAgentCollabCoeff')
    _,advance,collisions=a.bootstrap()
    from gym_collision_avoidance.envs import Config
    from gym_collision_avoidance.envs.agent import Agent
    from gym_collision_avoidance.envs.dynamics.UnicycleDynamics import UnicycleDynamics
    from gym_collision_avoidance.envs.policies.NonCooperativePolicy import NonCooperativePolicy
    from gym_collision_avoidance.envs.policies.RVOPolicy import RVOPolicy
    assert (Config.DT,Config.RVO_COLLAB_COEFF,Config.RVO_TIME_HORIZON)==(.1,.5,5.)
    def case(pair,i):
        np.random.seed(20261214+i)
        Config.DT=.1
        agents=[Agent(*r[:4],r[5],r[4],None,policy,UnicycleDynamics,[],idx)
                for idx,(r,policy) in enumerate(zip(pair,(RVOPolicy,NonCooperativePolicy),strict=True))]
        assert agents[0].policy.dt==.1
        return types.SimpleNamespace(agents=agents,observation=[{},{}],meta=dict(binary=NET_SHA,submodule=build.SUB,dt=.1))
    return case,advance,collisions

def inputs():
    t.check_receipt(build.ROOT/'LOCAL_READBACK.json')
    return [build.ROOT/'LOCAL_READBACK.json',BINARY,build.HERE,a.HERE,WHL,HERE,PROTO,t.ENTRY,mit.ENTRY,
            a.OUT/'LOCAL_READBACK.json',a.OUT/'CHECKED_RESULTS.json',a.AUTH,PRIOR/'LOCAL_READBACK.json',PRIOR/'CHECKED_RESULTS.json',
            Path(leases.__file__),Path(fixed.__file__)]

def register():
    assert not AUTH.exists() and not RUN.exists() and not OUT.exists()
    a.checked_source()
    t.check_receipt(a.OUT/'LOCAL_READBACK.json')
    t.check_receipt(PRIOR/'LOCAL_READBACK.json')
    cfg=read(a.AUTH)
    leases.verify_inputs(cfg)
    for i,pair in enumerate(mit.decode()):
        assert cfg['refs'][f'A{i}_source']['pair']==pair.tolist()
    pins=dict(cfg['inputs'])
    pins.update({base.pin(p):fixed.sha(p) for p in inputs()})
    write(AUTH,dict(cfg,inputs=pins,algorithm='MIT RVOPolicy',binary=NET_SHA))
    OUT.mkdir()

def end(role):
    p=OUT/role
    start=read(p/'START.json')
    assert fixed.base.service.startticks(start['pid'])!=start['startticks']
    assert read(p/'END.json')['state']=='PASS'

def main(role):
    a.guard()
    if role=='register':return register()
    order=['first','cold','collect','audit','close']
    for prior in order[:order.index(role)]:end(prior)
    leases.verify_inputs(read(AUTH))
    if role=='close':
        assert read(OUT/'CHECKED_RESULTS.json')['measured']==8
        t.receipt([AUTH,RUN,*inputs(),*sorted(p for p in OUT.rglob('*') if p.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    work.mkdir()
    write(work/'START.json',dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),cpu=14,role=role))
    try:
        os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(work/'mpl'),TMPDIR=str(work))
        if role in ('collect','audit'):
            leases.verify_inputs(read(RUN))
            t.check_receipt(OUT/'PREFLIGHT_READBACK.json')
        case,advance,collision=bootstrap()
        a.OUT,a.AUTH=OUT,AUTH
        if role in ('first','cold'):
            data=a.first(case)
            assert all(row['state']==old['state'] for row,old in zip(data,read(fixed.RUNS/'t906_author/first/ZERO.json'),strict=True))
            write(work/'ZERO.json',data)
            if role=='cold':
                assert data==read(OUT/'first/ZERO.json')
                t.receipt([AUTH,OUT/'first/ZERO.json',work/'ZERO.json'],OUT/'PREFLIGHT_READBACK.json')
                write(RUN,dict(inputs={base.pin(p):fixed.sha(p) for p in [AUTH,HERE,PROTO,OUT/'PREFLIGHT_READBACK.json']},episodes=8,steps=16000,optimizer=0))
        elif role=='collect':
            a.collect(case,advance,collision,read(OUT/'first/ZERO.json'))
        else:
            result=a.audit(case,read(OUT/'first/ZERO.json'))
            result['algorithm']='MIT RVOPolicy on original platform'
            write(OUT/'CHECKED_RESULTS.json',result)
            print(result['counts'],flush=True)
        a.guard()
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<32*2**20
        write(work/'END.json',dict(state='PASS',seconds=time.monotonic()-a.START,paused=a.paused))
        print(role,'PASS',flush=True)
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),attempts=len(list(OUT.glob('case_*/ATTEMPT.json'))),
          recorded_steps=sum(len(p.read_text().splitlines()) for p in OUT.glob('case_*/steps.jsonl'))))
        raise
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1])

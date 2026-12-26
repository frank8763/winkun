"""Only figure continuation, local closing plan and seal after the archived plot assertion."""
import fcntl,time,traceback,sys,shutil
from contextlib import ExitStack
from t1141_io import x,R,D,E,O,H,BASE,REG,STATUS,PRIOR,services,retired,rel,get,verify
FAIL=O/'T1141_FAIL_1797611692616036820.json'
HERE=O/'FIGURE_CONTINUATION.json'
def check(g):
    g.check(True)
    assert time.monotonic()-g.start<120 and not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists()
    assert list(O.glob('*FAIL*'))==[FAIL] and x.sha(FAIL)=='1bfb88e7e563ac9b7696309893be1e7b8d7313f4d94550414749e68e5a8f4268'
    assert not list(D.glob('T1141_FAIL*')) and x.sha(STATUS)==PRIOR and shutil.disk_usage(O).free>=40*2**30
def continue_plan(g):
    assert not HERE.exists() and not list(O.glob('overlap.*')) and not (O/'FIGURE.json').exists()
    assert x.sha(O/'FIGURE_PLAN.json')=='06e1c0afaadf7c3112c9990707dc67d432ddb95fb9fd599ed1d26dc98d4304ff'
    assert get('COMPONENT_INDEPENDENT')['status']=='PASS_ALGEBRA'
    paths=[FAIL,O/'FIGURE_PLAN.json',E/'t1141_finish.py',E/'t1141_figure_continued.py',D/'T1141_FIGURE_CONTINUATION.md']
    pins={rel(p):x.sha(p) for p in paths};verify(pins,g)
    x.write(HERE,dict(pins=pins,seconds=120,raw_decodes=0,**BASE,**x.identity()))
    print('continuation',x.sha(HERE))
def run(fn):
    assert fn.__name__ in ('continue_plan','draw','plan_seal','seal')
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();check(g);retired(x.read(FAIL))
        for k in ('REGISTRATION','COMPONENT_PLAN','FIGURE_PLAN'):
            v=get(k);retired(v);verify(v['pins'],g)
        if fn!=continue_plan:
            v=x.read(HERE);retired(v);verify(v['pins'],g)
        check(g)
        try:fn(g)
        except BaseException:
            x.write(O/('T1141_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(continue_plan)

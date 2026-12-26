"""Narrow continuation for one identified presentation failure only."""
import fcntl,subprocess,time,traceback
from contextlib import ExitStack
from t1139_io import x,O,E,D,R,BASE,get,rel,retired,verify,STATUS
FAIL=O/'T1139_FAIL_1797608993170976994.json'
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists() and not list(D.glob('T1139_FAIL*'))
    assert list(O.glob('*FAIL*'))==[FAIL] and x.sha(FAIL)=='1cf6b4e7582c7b9b2bca2fd2d6a08dcdb00c5a0d89a1650378dfd63cf3731ebc'
    assert time.monotonic()-g.start<120
def run(fn):
    assert fn.__name__ in ['continue_plan','plot','plan','seal']
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
        g=x.Guard();check(g)
        assert x.sha(O/'FIGURE_PLAN.json')=='df4ca8147b33f49edbb43cd8f54de441d684acb592ca9a9b8b70be3f6ae12ef3'
        assert x.sha(O/'REGISTRATION.json')=='507c796fa363a5feebdaa03c4f1832fa77ca588f6dd36197fef5945ebe21f8c9'
        retired(x.read(FAIL));assert x.read(FAIL)['phase']=='draw'
        assert x.sha(STATUS)==get('REGISTRATION')['prior_status']
        for key in ['REGISTRATION','SUFFIX_PLAN','FIGURE_PLAN']+([] if fn.__name__=='continue_plan' else ['PLOT_CONTINUATION']):
            v=get(key);retired(v);verify(v['pins'],g)
        if fn.__name__ in ['plan','seal']:assert (O/'FIGURE.json').is_file()
        try:fn(g,stack)
        except BaseException:
            x.write(O/('T1139_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise

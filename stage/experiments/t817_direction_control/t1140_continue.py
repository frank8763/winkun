"""Allow only the registered continuation after the identified synthetic-check error."""
import fcntl,subprocess,traceback,time
from contextlib import ExitStack
from t1140_io import x,O,R,E,D,S,REG,BASE,STATUS,rel,verify,retired,get
FAIL=O/'T1140_FAIL_1797609976118775063.json'
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists() and not list(D.glob('T1140_FAIL*'))
    assert list(O.glob('*FAIL*'))==[FAIL] and x.sha(FAIL)=='368fed50687705e2a35d56f15d53bddbb6bf013eacaf418d89ffa35bc5fa5cf7'
def authorize(g,stack):
    assert not (O/'INDEPENDENT.json').exists() and not (O/'AUDIT_CONTINUED_START.json').exists()
    assert x.sha(O/'AUDIT_START.json')=='dc0e27fb9b883beafc54637a8d35e987480c5a4c00e8daaa445cc77dd38e472c'
    a=get('AUDIT_START');assert a['reg']==x.sha(REG) and a['cases']==x.sha(O/'CASES.json') and a['result']==x.sha(O/'RESULT.json')
    for v in [a,get('START'),get('RESULT'),x.read(FAIL)]:retired(v)
    src=(E/'t1140_audit.py').read_text()
    for old,new in [["from t1140_io import","from t1140_continue import"],["miss(590,715)]==['timely','lag','grid','start']","miss(590,715),miss(590,695)]==['timely','lag','grid','grid','start']"],["return 15\n","return 16\n"],["AUDIT_START","AUDIT_CONTINUED_START"]]:
        assert old in src;src=src.replace(old,new)
    assert src==(E/'t1140_audit_continued.py').read_text()
    files=[E/'t1140_continue.py',E/'t1140_audit_continued.py',D/'T1140_AUDIT_CONTINUATION.md',*O.glob('*.json')]
    x.write(O/'AUDIT_PLAN.json',dict(pins={rel(p):x.sha(p) for p in files},seconds=210,previous_decoded=0,
        max_records=583200,case_intervals=[[415,490],[395,490]],**x.identity(),**BASE))
    print('continued audit pinned',x.sha(O/'AUDIT_PLAN.json'))
def run(fn):
    assert fn.__name__ in ['authorize','audit','plan','draw','seal']
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
        g=x.Guard();check(g)
        assert x.sha(REG)=='53aa9d5b4037239226b2d9b64963a9e1e56f6e7e3e86b38d67fed21ee330cd09'
        assert x.sha(STATUS)==get('REGISTRATION')['prior_status']
        for k in ['REGISTRATION']+([] if fn is authorize else ['AUDIT_PLAN']):
            v=get(k);retired(v);verify(v['pins'],g)
        if fn.__name__ not in ('authorize','audit'):assert (O/'INDEPENDENT.json').exists()
        try:fn(g,stack)
        except BaseException:
            x.write(O/('T1140_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(authorize)

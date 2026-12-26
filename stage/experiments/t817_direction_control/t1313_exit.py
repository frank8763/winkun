"""T1313 exit fix. Keep raw returns separate from authenticated stage results."""
from t1178_control import ROOT,rel,put,sha,health
from pathlib import Path
import os
def guarded_return(out,role,compute):
    """Run inside the already admitted child. Never publish a result on its behalf."""
    assert role.isidentifier() and out.resolve()==out and out.is_relative_to(ROOT/'stage/runs')
    assert Path.cwd()==ROOT and os.sched_getaffinity(0)=={14}
    assert not (out/'STOP').exists()
    raw=out/(role+'_UNVERIFIED.json')
    assert not raw.exists() and not (out/(role+'.json')).exists()
    fd=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        try:
            value=compute()
            cwd=Path.cwd()
            # Preserve the return before re-entering the admission routine.
            put(raw,dict(status='UNVERIFIED',end_cwd=str(cwd),affinity=sorted(os.sched_getaffinity(0)),value=value))
        finally:
            os.fchdir(fd)
    finally:
        os.close(fd)
    assert cwd in {ROOT,ROOT/'stage/runtime/mk-mini'} and Path.cwd()==ROOT
    assert not (out/'STOP').exists() and os.sched_getaffinity(0)=={14}
    h=health()
    return value,dict(unverified=rel(raw),digest=sha(raw),native_end=str(cwd),restored=str(Path.cwd()),health=h)

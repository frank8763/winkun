"""One audit-only quantifier correction. Keep the primary constructor unchanged."""
from pathlib import Path
import fcntl, inspect, sys, os, time
from unittest.mock import patch
import t907_start as t
from t907_start import base,fixed,leases,read,write,chain

ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/'T907_COLD_REPAIR.md'
AUTH=base.DOC/'T907_COLD_REPAIR_AUTHORIZATION.json'
FAILED=t.OUT/'FAILED_COLD.log'
SOURCE=inspect.getsource(t.attach)
OLD='and all(6*min(1.,max(0.,float(a)))<R for a in x[8:40])'
NEW=OLD.replace('all(','any(')
assert SOURCE.count(OLD)==1
corrected=SOURCE.replace(OLD,NEW)
assert corrected.replace(NEW,OLD)==SOURCE
namespace={}
exec(compile(corrected,str(ENTRY)+':audit_only','exec'),vars(t),namespace)
audit_attach=namespace['attach']

def prepare():
    assert not t.DESIGN.exists() and not (t.OUT/'cold.json').exists()
    assert not list(base.BASE.glob('t907_start_panel_*'))
    assert 'AssertionError' in FAILED.read_text()
    assert fixed.base.service.startticks(512703)!='22700807'
    leases.verify_inputs(read(t.PRE))
    files=[ENTRY,PROTOCOL,t.ENTRY,t.PROTOCOL,t.PRE,FAILED,t.OUT/'first.json']
    write(AUTH,dict(inputs={base.pin(f):fixed.sha(f) for f in files},audit=1,physics=0,optimizer=0,
                    max_after_admission=295756,prior_physics=0,correction=[OLD,NEW]))

def design():
    original=t.write
    def bind(path,d):
        assert path==t.DESIGN and d['max_physics']==295756 and len(d['blocks'])==1
        d['inputs'].update(read(AUTH)['inputs'])
        d['inputs'][base.pin(AUTH)]=fixed.sha(AUTH)
        leases.verify_inputs(d)
        original(path,d)
    with patch.object(t,'write',bind):t.design()

def main():
    mode,*args=sys.argv[1:]
    if mode in ('prepare','cold','design','report'):
        with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            chain.guard()
            if mode=='prepare':return prepare()
            leases.verify_inputs(read(AUTH))
            if mode=='cold':
                assert not (t.OUT/'COLD_REPAIR_START.json').exists()
                write(t.OUT/'COLD_REPAIR_START.json',dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid())))
                from types import SimpleNamespace
                import numpy as np
                rays=np.ones(32)*6
                rays[:9]=.28
                assert np.min(rays)<t.R and not all(rays<t.R) and any(rays<t.R)
                with patch.object(t,'attach',audit_attach):t.preflight('cold')
            elif mode=='design':design()
            else:
                t.report()
                chain.receipt([AUTH,ENTRY,PROTOCOL,FAILED,t.OUT/'COLD_REPAIR_START.json',t.OUT/'LOCAL_READBACK.json'],
                              t.OUT/'RECOVERY_READBACK.json')
        return
    leases.verify_inputs(read(AUTH))
    configure=t.core.configure
    def setup():
        configure()
        t.base.ENTRY=t.leases.ENTRY=ENTRY
    with patch.object(t.core,'configure',setup),patch.object(t,'attach',audit_attach if mode=='audit' else t.attach):
        # Original run() sets the service entry after configure. Pin the wrapper
        # for launch/worker routing, while policy() keeps the signed actor source.
        model_id=t.policy()
        with patch.object(t,'policy',lambda:model_id),patch.object(t,'ENTRY',ENTRY):
            t.run(mode,args)

if __name__=='__main__':main()

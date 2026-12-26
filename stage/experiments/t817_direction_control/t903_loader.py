"""Restore matched T893 loader metadata. Never change the T903 readout or reuse a run."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import os,sys
import numpy as np
import t903_side as t
from t903_side import s,core,fixed,base,read,leases
ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/'T903_LOADER_RECOVERY.md'
DESIGN=base.DOC/'T903_LOADER_DESIGN.json'
NAMES=[f't903_loader_panel_{i:02d}' for i in range(8)]
OLD=t.DESIGN
ORIGINAL=t.NAMES[:]
construct=t.model
configure=core.configure

def original():
    orig=base.BASE/ORIGINAL[0]
    base.window.small.checked_members(orig/'LOCAL_READBACK.json')
    leases.verify_inputs(read(fixed.authorization(ORIGINAL[0])))
    p=read(orig/'PROGRESS.json')
    assert p['state']=='INCOMPLETE' and p['native_attempts']==p['steps_recorded']==p['completed']==0
    assert not (orig/'GO.json').exists() and not list(orig.glob('ATTEMPT*'))
    assert fixed.base.service.startticks(p['supervisor'])!=p['startticks']
    assert all(fixed.base.service.startticks(w['pid'])!=w['startticks'] for w in p['workers'].values())
    assert all(not (base.BASE/n).exists() and not fixed.authorization(n).exists() for n in ORIGINAL[1:])
    return orig

def model(L,arg,full=False):
    with patch.object(core,'DESIGN',s.parent.DESIGN):
        return construct(L,arg,full)

def setup():
    configure()
    base.ENTRY=leases.ENTRY=ENTRY

def prepare():
    assert os.sched_getaffinity(0)<=leases.resource_sample()[0]
    orig=original()
    assert not DESIGN.exists() and all(not fixed.authorization(n).exists() and not (base.BASE/n).exists() for n in NAMES)
    d=read(OLD)
    leases.verify_inputs(d)
    d['blocks']={n:d['blocks'][old] for n,old in zip(NAMES,ORIGINAL,strict=True)}
    d['order']=NAMES
    for p in [OLD,ENTRY,PROTOCOL,orig/'LOCAL_READBACK.json',fixed.authorization(ORIGINAL[0])]:
        d['inputs'][base.pin(p)]=fixed.sha(p)
    leases.verify_inputs(d)
    base.dump(DESIGN,d)
    print('locked',len(d['inputs']),flush=True)

def preflight():
    assert os.sched_getaffinity(0)=={14} and 14 in leases.resource_sample()[0]
    original()
    d=read(DESIGN)
    leases.verify_inputs(d)
    sys.path.insert(0,str(base.ref.GEOMETRY.parent))
    sys.path.insert(0,str(ENTRY.parent.parent/'t786_ppo_retention_baseline'))
    import t786_learner as L
    assert os.sched_getaffinity(0)=={14}
    table=read(s.OUT/'CHECKED_RESULTS.json')['table']
    with patch.object(sys,'argv',[str(ENTRY),'audit']),L.torch.no_grad():
        for arm in t.ARMS:
            q,=model(L,(core.PARENT,arm))
            assert q.phash()==d['policies'][arm]
            for i in range(8):
                assert 14 in leases.resource_sample()[0]
                base.set_stream(q,None)
                with np.load(fixed.ROOT/table[t.task(i)]['static']['new']['trace']) as z:
                    act,_,_,_=q.step(L.torch.from_numpy(z['states'][:1]),None)
                    assert act[0,0].item()==z['actions'][0,0]
                    if arm=='live':assert np.array_equal(act[0].numpy(),z['actions'][0])
            print(arm,'8 first packets PASS',flush=True)

def main():
    if sys.argv[1]=='prepare':return prepare()
    with ExitStack() as stack:
        for obj,key,v in [(t,'DESIGN',DESIGN),(t,'NAMES',NAMES),(t,'model',model),(core,'configure',setup)]:
            stack.enter_context(patch.object(obj,key,v))
        if sys.argv[1]=='preflight':return preflight()
        if sys.argv[1]=='execute':original()
        t.main()
if __name__=='__main__':main()

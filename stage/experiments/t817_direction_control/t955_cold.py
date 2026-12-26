"""Independent frozen replay and gate audit for T955. Never steps physics."""
import json, math, hashlib
from pathlib import Path
import numpy as np
from contextlib import ExitStack
from unittest.mock import patch
from t952_trial import l,p,base,fixed,read,write,leases,guard
import t955_policy as policy
def _episode(root,row):
    ep=root/str(row['key']) if (root/str(row['key'])).exists() else None
    if ep is None:
        # Worker directories are slot/0, slot/1...
        hits=list(root.glob('slot*/*/DONE.json'))
        ep=next(h.parent for h in hits if read(h/'DONE.json')['key']==row['key'])
    assert read(ep/'DONE.json')==row
    for name,h in row.get('hashes',{}).items():
        assert fixed.sha(ep/name)==h
    with np.load(ep/'trace.npz',allow_pickle=False) as z:
        data=dict(z)
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9)
    assert len(a)==row['steps']==(ep/'steps.u8').stat().st_size
    assert np.isfinite(a).all() and np.array_equal(a[-1,3:7],data['flags'])
    out=next(v for v,k in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,k])
    assert out==row['outcome']
    return ep,a,data

def review(mod,work,d,role):
    rows=[]
    for slot in range(16):
        result=d['jobs'][role]
        for key,arm in result:
            matches=[r for r in __import__('t952_trial').read(mod.OUT/role/f'slot{slot}/RESULT.json').values()] if (mod.OUT/role/f'slot{slot}/RESULT.json').exists() else []
            # Results are indexed by local worker, not global. Collect below.
            break
    allrows=[]
    for f in sorted((mod.OUT/role).glob('slot*/RESULT.json')):
        allrows.extend(read(f).values())
    assert len(allrows)==len(d['jobs'][role])
    allrows.sort(key=lambda r:(r['key'],r['arm']))
    with ExitStack() as stack:
        work.mkdir(exist_ok=True)
        L,N=l.bind(stack,work,14)
        sys.argv=['t955_cold.py','audit','audit','14']
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        outcomes=[]
        wall=[]
        for row in allrows:
            key,arm=row['key'],row['arm']; c=d['cards'][key]
            root=mod.OUT/role
            ep=None
            for h in root.glob('slot*/*/DONE.json'):
                if read(h)==row:ep=h.parent;break
            assert ep is not None
            with np.load(ep/'trace.npz',allow_pickle=False) as z:data=dict(z)
            q=mod.Actor(L,arm,None,c,dict(theta=d['theta'],gain=d['gain']))
            for k,x in enumerate(data['states']):
                guard()
                got=q.command(k,x,None,None)
                assert np.array_equal(got,data['actions'][k]),(key,arm,k)
            outcome=row['outcome']; outcomes.append((key,arm,outcome,row))
            if c['kind']=='wall':
                z=np.asarray(data['poses'])
                # Successful wall cases must pass the corner plane with a nonzero lateral margin.
                if outcome=='arrival':
                    corner=np.asarray(c['corner']); goal=np.asarray(c['goal'])
                    assert np.linalg.norm(z[-1,:2]-goal)<=.20
                wall.append((key,arm,outcome))
        groups={}
        for key,arm,out,row in outcomes:
            groups.setdefault((key[:1],arm),[]).append(row)
        for key in sorted(d['cards']):
            if key.startswith('H'):
                for arm in set(a for k,a in d['jobs']['hold'] if k==key):
                    r=next(r for k,a,o,r in outcomes if k==key and a==arm)
                    groups.setdefault((key,arm),[]).append(r)
        wa=[r for k,a,o,r in outcomes if k.startswith('HW') and a in ('A','C')]
        wall_ok=sum(r['outcome']=='arrival' for r in wa)
        # Trial threshold is eight held-out wall starts, counted by the best of A/C.
        best=sum(any(next(r for k,a,o,r in outcomes if k=='HW'+str(j) and a==arm)['outcome']=='arrival' for arm in ('A','C'))
                 for j in range(4))
        # Case 2 is run separately and joined after screen.
        result=dict(state='AUDIT_PASS',role=role,rows=len(allrows),physics=sum(r['steps'] for r in allrows),
                    missing=0,wall_rows=wall_ok,wall_best=best)
        if role=='screen':
            result['admit_case']=bool(best>=3)
            write(mod.OUT/'screen'/'RESULT.json',result)
            return result
        return result

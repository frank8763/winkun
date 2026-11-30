"""Two deterministic screens, a single exact loss replay, and conditional takeover."""
from pathlib import Path
import fcntl
import importlib.util
import io
import os
import sys
import time
import traceback

import numpy as np
import screen_contract as P

# Reuse the independently audited T789 simulator and tape reconstruction.
previous = P.HERE.parent/'t789_recovery_qualification'
sys.path.insert(0,str(previous))
spec = importlib.util.spec_from_file_location('t789_recovery_runner',previous/'run.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
R.P = P


def run(mode,end):
    import t786_learner as L

    inputs = P.inputs()
    old, current = L.make_actor(), L.make_actor()
    old.sample = current.sample = False
    checkpoint = L.torch.load(P.ROOT/inputs['checkpoint']['path'],map_location='cpu',weights_only=False)
    assert checkpoint['base']==inputs['base_actor']['sha256']
    weights = checkpoint['adapters']
    L.set_adapters(current,weights)
    assert checkpoint['policy_hash']==current.phash()
    contract, archive = R.prepare_contract(inputs,old,L)
    profile = io.BytesIO()
    np.savez(profile,states=np.zeros((234,120),'f4'),commands=np.zeros((234,6),'f4'),
             carries=np.zeros((234,128),'f8'),hold=np.zeros((234,32),'u1'),
             flags=np.zeros((234,5),'u1'),poses=np.zeros((234,3),'f8'),
             integration=np.zeros((2,203),'f8'),allowance=np.zeros(16384,'u1'))
    assert profile.tell()<=P.SLOT
    R.C.DOC = R.C.OUT = P.OUT
    R.C.requests = lambda:[(name,None) for name in P.TASKS]
    main = mode=='main'
    started_worker = False

    def take(name, arm, cut=None, parent=None):
        if main:
            record = R.collect(name,arm,weights,old,cut,parent,end)
        else:
            record = R.load(P.OUT/f'{name}_{arm}.npz')
        result = R.check(name,arm,record,cut,parent,contract['tasks'][name]['job'],current,old,L.torch)
        return record,result

    screened = []
    selected = None
    repro = repair = None
    confirmed = None
    qualification = 'NO_OBSERVED_LOSS'
    try:
        if main:
            P.save(P.OUT/'INPUT_CONTRACT.json',contract)
            R.Native.start(0,end)
            started_worker = True
            assert [R.Native.collect(i,weights,True) for i in range(2)]==['ZERO_STEP_PASS']*2
            assert time.time()<end-105
            P.save(P.OUT/'PREFLIGHT.json',dict(state='PASS',native_reset_checks=2,physics=0,
                   cap_per_episode=23334,record_bound=profile.tell(),checkpoint=inputs['checkpoint']))
        else:
            assert P.read(P.OUT/'PREFLIGHT.json')['state']=='PASS'
            assert P.read(P.OUT/'INPUT_CONTRACT.json')==contract
        for name in P.TASKS:
            tape,row = take(name,'screen')
            screened.append(row)
            if selected is None and not row['safe']:
                selected = (name,tape)
        if selected is not None:
            name,parent = selected
            tape,repro = take(name,'repeat')
            repro['exact'] = tape.keys()==parent.keys() and all(R.same(tape[k],parent[k]) for k in parent)
            qualification = 'REPLAY_MISMATCH'
            if repro['exact']:
                confirmed = name
                qualification = 'NO_ALIGNED_DEVIATION'
                cut = R.cut_point(parent,archive[name])
                if cut is not None:
                    _,repair = take(name,'takeover',cut,parent)
                    if not repair['changed']:
                        qualification = 'NO_EXECUTED_CHANGE'
                    else:
                        qualification = 'SAFE_TAKEOVER' if repair['safe'] else 'TAKEOVER_FAILED'
    finally:
        if started_worker:
            assert R.Native.close()==os.getpid()

    items = screened + [r for r in (repro,repair) if r is not None]
    physics = sum(r['physics'] for r in items)
    assert 2<=len(items)<=4 and physics<=93336
    records = {f'{r["id"]}_{r["arm"]}.npz' for r in items}
    assert {p.name for p in P.OUT.glob('*.npz')}==records
    result = dict(screen=screened, observed_losses=[r['id'] for r in screened if not r['safe']],
                  exact_replay=repro,confirmed_loss=confirmed,takeover=repair,qualification=qualification,
                  native=len(items),physics=physics,commands=4+len(items),optimizer=0,audit_native=0)
    if not main:
        assert P.read(P.OUT/'main.json')==result
    P.save(P.OUT/(mode+'.json'),result)


def entry():
    mode = sys.argv[1]
    assert __debug__ and mode in ('main','audit')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    a = P.read(P.DOC/'AUTHORIZATION.json')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert a['units']==P.UNITS and a['optimizer']==0 and time.time()<end<=a['absolute_end']
    assert a['manifest_sha256']==P.MANIFEST_SHA and a['user_source']==P.APPROVAL
    assert P.UNITS[mode] in P.read(P.NIGHT/'REGISTERED_UNITS.json')['units']
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='main':
            P.OUT.mkdir()
        P.save(P.OUT/(mode+'_start.json'),dict(pid=os.getpid(),epoch=time.time(),end=end))
        try:
            run(mode,end)
        except BaseException:
            (P.OUT/(mode+'_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__=='__main__':
    entry()

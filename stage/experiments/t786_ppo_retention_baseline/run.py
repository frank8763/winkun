"""Explicitly registered A main or independent audit. No successor dispatch."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import fcntl
import io
import json
import multiprocessing
import os
import sys
import time
import traceback

import numpy as np
import t786_contract as C
import t786_native as native


def save(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def authorize(mode):
    a=C.read(C.DOC/'AUTHORIZATION.json')
    night=C.read(C.NIGHT/'AUTHORIZATION.json')
    unit=f'stage-night-t786-{mode}.service'
    assert mode in ('main','audit') and a['id']=='T786' and a['only_arm']=='A'
    assert a['units'][mode]==unit and unit in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    registry=C.read(C.NIGHT/'REGISTERED_UNITS.json')
    assert unit in registry['units'] and registry['owners'][unit]=='learning'
    assert a['max_backward_per_role']==80 and a['actor_per_role']==16 and a['value_per_role']==64
    assert any(r['id']=='T786' for r in C.read(C.NIGHT/'LEDGER.json')['roots'])
    clock=float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert time.time()<clock<=min(a['learning_stop'],night['learning_stop'])
    assert C.file_sha(C.DOC/'INPUT_CONTRACT.json')==a['input_contract_sha256']
    assert json.loads(json.dumps(C.build()))==C.read(C.DOC/'INPUT_CONTRACT.json')
    return clock


def raw(i):
    with np.load(C.OUT/f'episode_{i:02d}.npz',allow_pickle=False) as a:
        return dict(a)


def run(mode,end):
    import t786_learner as L
    from t665_native import G
    G._real_affinity(0,{14})
    obj=L.make()
    audit=mode=='audit'
    if audit:
        from subprocess import check_output
        pid=check_output(['systemctl','--user','show','stage-night-t786-main.service','-pMainPID','--value'],text=True).strip()
        assert pid=='0' and (C.OUT/'main.json').is_file()
    p=C.read(C.DOC/'INPUT_CONTRACT.json')
    schedule=C.requests()
    outcomes=[]
    trace=[]
    batch_sums=[]
    with ExitStack() as stack:
        pools=[]
        if not audit:
            for i in range(2):
                pool=stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')))
                pools.append(pool)
            starts=[pool.submit(native.start,i,end) for i,pool in enumerate(pools)]
            save(C.OUT/'workers.json',[f.result() for f in starts])
            checks=[pool.submit(native.collect,i,L.adapters(obj[0]),True) for i,pool in enumerate(pools)]
            assert [f.result() for f in checks]==['ZERO_STEP_PASS']*2
        def step(kind,k,phase):
            assert time.time()<end
            entry=[batch,kind,k,phase]
            with (C.OUT/(mode+'_steps.jsonl')).open('a') as file:
                file.write(json.dumps(entry)+'\n')
            trace.append(entry)
        for batch in range(5):
            begin=4*batch
            finish=begin+4 if batch<4 else 22
            if not audit:
                weights=L.adapters(obj[0])
                for start in range(begin,finish,2):
                    futures=[pool.submit(native.collect,start+i,weights) for i,pool in enumerate(pools)]
                    for f in futures:
                        f.result()
            rows=[raw(i) for i in range(begin,finish)]
            scores=[L.verify(obj[0],a,*schedule[i],p) for i,a in enumerate(rows,begin)]
            outcomes.extend(scores)
            if batch<4:
                L.update(obj,rows,scores,step)
                state=L.checkpoint(obj)
                batch_sums.append(L.M.digest(state))
                if batch in (1,3):
                    path=C.OUT/f'after_batch_{batch+1}.pt'
                    if audit:
                        loaded=L.torch.load(path,weights_only=False,map_location='cpu')
                        assert L.M.digest(loaded)==batch_sums[-1]
                    else:
                        b=io.BytesIO()
                        L.torch.save(state,b)
                        assert b.tell()<=2**20
                        with path.open('xb') as f:
                            f.write(b.getbuffer())
        if not audit:
            exits=[pool.submit(native.close) for pool in pools]
            assert [f.result() for f in exits]==C.read(C.OUT/'workers.json')
    assert len(trace)==160 and sum(r['physics'] for r in outcomes)<=943868
    gained=[name for name,r in zip(C.NEW,outcomes[20:],strict=True) if r['safe']]
    lost=[name for name,r in zip(C.OLD,outcomes[16:20],strict=True) if not r['safe']]
    result=dict(verdict=C.verdict(gained,lost),gained=gained,lost=lost,ordered_outcomes=outcomes,
                batch_state_hashes=batch_sums, native_records=22, native_commands=28,
                raw_hashes=[C.file_sha(C.OUT/f'episode_{i:02d}.npz') for i in range(22)])
    if audit:
        assert result==C.read(C.OUT/'main.json')
        assert (C.OUT/'main_steps.jsonl').read_bytes()==(C.OUT/'audit_steps.jsonl').read_bytes()
    save(C.OUT/(mode+'.json'),result)


def main():
    if not __debug__:
        raise RuntimeError('Requires Python assertions')
    mode=sys.argv[1]
    end=authorize(mode)
    with (C.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert C.OUT.is_dir()
        save(C.OUT/(mode+'_start.json'),dict(pid=os.getpid(),epoch=time.time(),end=end))
        try:
            run(mode,end)
        except BaseException:
            (C.OUT/(mode+'_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__=='__main__':
    main()

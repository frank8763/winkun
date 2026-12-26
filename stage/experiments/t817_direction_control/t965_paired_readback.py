"""Check common-input commands and all physical clearance traces. No simulation or fit."""
import fcntl,os
from pathlib import Path
import numpy as np
import t965_trial as s
from t965_evidence import REPORT
def inspect():
    s.cal.resource();s.t.check_receipt(s.OUT/'LOCAL_READBACK.json')
    obs=s.read(s.AUTH)['cards'];tests=s.end('score')['labels']
    out={}
    for i in range(32):
        s.guard();k=f'H{i:02d}';items={};common=None
        for j,name in enumerate(s.TEST):
            n=i+32*j;v=tests[n];ep=s.OUT/'test'/f'slot{n%16}'/str(n//16)
            assert v['key']==k and v['arm']==name
            with np.load(ep/'trace.npz',allow_pickle=False) as f:
                if common is None:common=f['states'][0].copy()
                assert np.array_equal(f['states'][0],common)
                act=f['actions'][0].astype('f8')
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')[:,20:22]
            assert len(g)==v['steps']+1
            gap=g.min(0).copy()
            if v['contact'] is not None:gap[v['contact']]=0.
            assert gap.tolist()==v['gap'][:2]
            items[name]=dict(action=act.tolist(),gap_cm=(gap*100).tolist(),gap_time_s=(g.argmin(0)*.002).tolist(),
                 side=v['contact'],clear=v['clear'],steps=v['steps'])
        delta=np.subtract(items['split']['action'],items['initial']['action'])
        out[k]=dict(layout=obs[k]['layout'],direction=int(np.sign(obs[k]['paths'][0][0][2])),arms=items,first_delta=delta.tolist())
    train=s.end('fit')['labels']
    both=[k for k in sorted({v['key'] for v in train}) if {v['contact'] for v in train if v['key']==k}>={0,1}]
    summary=dict(front_and_rear_contact_within_train_start=both,
        drive_down=sum(r['first_delta'][0]<0 for r in out.values()),steer_down=sum(r['first_delta'][1]<0 for r in out.values()),
        D_vs_A_clear_lost=[k for k,r in out.items() if not r['arms']['split']['clear'] and r['arms']['initial']['clear']],
        D_vs_A_clear_new=[k for k,r in out.items() if r['arms']['split']['clear'] and not r['arms']['initial']['clear']])
    print(summary)
    s.write(REPORT/'COMMON_INPUT.json',dict(scope='post hoc descriptive check only',summary=summary,rows=out))
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={14}
    with (s.fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);inspect()


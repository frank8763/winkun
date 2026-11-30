"""Archive, actual reset, deployment arithmetic and worst-size checks."""
import io
import json
import os
import sys
import time
import numpy as np

import t786_contract as C
import t786_learner as L
import t786_native as N


def fixture(archive, name, q):
    count=len(archive['states'])
    boundary=np.maximum(np.abs(archive['poses'][:,:2]).max(1),np.abs(archive['next_poses'][:,:2]).max(1))
    return dict(task=np.array(name), seed=np.int64(-1), policy=np.array(q.phash()),
                states=archive['states'], raw=archive['raw_actions'], location=archive['locations'],
                actions=archive['actions'], flags=archive['end_flags'], counts=archive['native_counts'],
                poses=archive['poses'], last_pose=archive['next_poses'][-1], hold_sha256=archive['hold_sha256'],
                initial=archive['initial_native_integration'], final=archive['final_native_integration'],
                goal=archive['task_goal_xy'],scene=np.array(bytes(archive['scene_sha256']).hex()),max_abs_xy=boundary)


def main():
    started=time.monotonic()
    expected=C.read(C.DOC/'INPUT_CONTRACT.json')
    assert json.loads(json.dumps(C.build()))==expected
    q=L.make_actor()
    archived_rows=0
    slots=[]
    for name,entry in expected['tasks'].items():
        with np.load(entry['reference'],allow_pickle=False) as archive:
            a=fixture(archive,name,q)
        summary=L.verify(q,a,name,None,expected)
        assert summary['safe']==(name in C.OLD)
        archived_rows+=len(a['states'])
        b=io.BytesIO()
        for k in ['states','raw','location','actions','flags','counts','poses','hold_sha256','max_abs_xy']:
            a[k]=np.repeat(a[k][:1],642,axis=0)
        np.savez(b,**a)
        slots.append(b.tell())
    assert max(slots)<=C.SLOT

    # Verify the clipping is many-to-one but does not change the latent PPO ratio.
    torch=L.torch
    old=torch.tensor([[1.15,-1.15]],dtype=torch.float64)
    raw=torch.tensor([[1.2,-1.2]],dtype=torch.float64)
    shifted=old + .01
    assert torch.equal(old.clamp(-1,1).float(), raw.clamp(-1,1).float())
    ratio=(L.density(shifted,raw)-L.density(old,raw)).exp()
    assert abs(float(ratio)-np.exp(-.04))<1e-12
    assert [C.verdict(g,l) for g,l in ((1,1),(1,0),(0,1),(0,0))]==[
        'ACQUISITION_AND_FORGETTING','ACQUISITION_WITHOUT_OBSERVED_FORGETTING',
        'FORGETTING_WITHOUT_ACQUISITION','NEITHER_OBSERVED']
    receipt=dict(archive_tasks=len(expected['tasks']), archive_causal_rows=archived_rows,
                 max_uncompressed_record_bytes=max(slots), reset_checks=0, physics=0,
                 optimizer=0, backward=0, elapsed_s=time.monotonic()-started)
    if len(sys.argv)>1 and sys.argv[1]=='reset':
        # Use a separate retained scratch directory and never call native step.
        C.OUT.mkdir()
        end=float(os.environ['STAGE_NIGHT_ACTION_STOP'])
        N.start(0,end,preflight=True)
        try:
            numbers=[0,2,*range(16,22)]
            for i in numbers:
                assert N.collect(i,L.adapters(q),True)=='ZERO_STEP_PASS'
            receipt['reset_checks']=len(numbers)
        finally:
            N.close()
    receipt['elapsed_s']=time.monotonic()-started
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()

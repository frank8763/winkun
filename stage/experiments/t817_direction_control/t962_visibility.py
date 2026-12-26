"""Post hoc exposure check only. No fitting, model execution, or dynamics."""
from pathlib import Path
import time,os,fcntl,traceback,hashlib
from collections import Counter
import numpy as np
from t952_trial import fixed,base,read,write,smt,leases,t
from t962_paper_check import available
HERE=Path(__file__).resolve()
RUN=fixed.RUNS/'t959_paired'
PRIOR=fixed.RUNS/'t962_review/POSTHOC.json'
AUTH=base.DOC/'T959_PAIRED_AUTHORIZATION.json'
OUT=fixed.RUNS/'t962_visibility'
def work(i,until):
    cpu=smt.CPUS[i];os.sched_setaffinity(0,{cpu});available(cpu,until)
    pid=os.getpid();ticks=fixed.base.service.startticks(pid)
    actual=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[36])
    assert actual==cpu
    cards=read(AUTH)['cards']
    paths=read(RUN/'test/RESULT.json');old=read(PRIOR)['old']['comparisons']['reward']
    rows=[]
    for j,v in enumerate('BCD'):
        available(cpu,until)
        key=f'{i:02d}'+v
        record=dict(key=key,shadow=cards[key]['shadow'])
        data={}
        for a,arm in enumerate(('T950','pulse','reward','T952')):
            index=a*48+3*i+j
            path=RUN/'test'/f'slot{index%16}'/str(index//16)
            r=read(path/'DONE.json');assert r==paths[index] and r['arm']==arm and r['key']==key
            assert fixed.sha(path/'trace.npz')==r['hashes']['trace.npz']
            with np.load(path/'trace.npz',allow_pickle=False) as tr:data[arm]={k:tr[k] for k in ('states','actions','ids')}
            record[arm]=dict(arrival=r['outcome']=='arrival',clear=r['outcome']=='arrival' and r['min_gap']>=.05)
        u,b=data['reward'],data['T952']
        k=next(h for h,(x,y) in enumerate(zip(u['actions'],b['actions'])) if not np.array_equal(x,y))
        assert k==old['first_action_index'][key]<40
        assert np.array_equal(u['states'][:k+1],b['states'][:k+1])
        assert np.array_equal(u['ids'][:k+1],b['ids'][:k+1])
        assert all(np.array_equal(d['ids'][0],b['ids'][0]) for d in data.values())
        record.update(first=k,at_reset=[int((b['ids'][0]==h).sum()) for h in range(3)],
            at_first=[int((b['ids'][k]==h).sum()) for h in range(3)],
            rear_missed_0_to_8_inclusive=int((~(b['ids'][:41]==1).any(axis=1)).sum()))
        rows.append(record)
    for name in ['first','at_reset','at_first','rear_missed_0_to_8_inclusive']:
        assert rows[0][name]==rows[1][name]==rows[2][name]
    write(OUT/f'{i:02d}.json',dict(pid=pid,ticks=ticks,cpu=actual,rows=rows))
def main():
    until=time.monotonic()+300;available(14,until);smt.topology()
    assert not OUT.exists() and read(RUN/'audit/RESULT.json')['state']=='AUDIT_PASS'
    t.check_receipt(fixed.RUNS/'t962_review/LOCAL_READBACK.json')
    while leases.resource_sample()[0]!=set(range(8,16)):
        assert time.monotonic()<until;time.sleep(.5)
    OUT.mkdir()
    write(OUT/'INPUTS.json',dict(scope='Post hoc first action difference and 0–8 s ray hits for 16 roots, no fitting, no simulation',
        seconds=300,inputs={base.pin(x):fixed.sha(x) for x in [HERE,Path(__file__).with_name('t962_paper_check.py').resolve(),PRIOR,AUTH,RUN/'test/RESULT.json',RUN/'audit/RESULT.json']}))
    kids=[]
    for i in range(16):
        pid=os.fork()
        if pid==0:
            try:work(i,until)
            except BaseException:
                write(OUT/f'FAILED_{i}.json',dict(error=traceback.format_exc()));os._exit(1)
            os._exit(0)
        kids.append(pid)
    assert not any([os.waitpid(pid,0)[1] for pid in kids])
    rows=[]
    for i,k in enumerate(kids):
        v=read(OUT/f'{i:02d}.json')
        assert v['pid']==k and v['cpu']==smt.CPUS[i] and fixed.base.service.startticks(k)!=v['ticks']
        rows.extend(v['rows'])
    leases.verify_inputs(read(OUT/'INPUTS.json'))
    roots=rows[::3]
    assert all(bool(r['at_reset'][2])!=r['shadow'] for r in roots)
    a=read(RUN/'audit/RESULT.json')
    detail={}
    for shadow in [True,False]:
        selected=[r for r in rows if r['shadow']==shadow]
        assert len(selected)==24
        for arm in ('T950','pulse','reward','T952'):
            assert all(r[arm]['clear']==a['items'][arm][r['key']]['clear'] for r in selected)
        detail['third_unseen' if shadow else 'third_seen']={arm:[sum(r[arm][k] for r in selected) for k in ('arrival','clear')] for arm in ('T950','pulse','reward','T952')}
    res=dict(roots=len(roots),pair_at_start=sum(min(r['at_reset'][:2])>0 for r in roots),
        pair_at_first_difference=sum(min(r['at_first'][:2])>0 for r in roots),
        any_rear_dropout_by_8s=sum(r['rear_missed_0_to_8_inclusive']>0 for r in roots),
        groups=detail,physics=0,updates=0,posthoc=True)
    write(OUT/'RESULT.json',res)
    t.receipt([HERE,*sorted(OUT.glob('*.json'))],OUT/'LOCAL_READBACK.json')
    print(res)
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()

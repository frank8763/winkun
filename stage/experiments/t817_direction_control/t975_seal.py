"""Seal the new report only after re-reading the archival evidence."""
import fcntl, re, struct
from t975_report import E, R, D, raw, out, auth, read, cal, verify, t, fixed


def seal():
    from t975_first_breach import first_breach
    assert read(out/'FIRST_BREACH.json')==first_breach()
    assert read(out/'CHECK.json')==verify()
    z=read(out/'CHECK.json')
    assert z['receipt_count']==4001 and z['passed']==False
    assert z['physical']==dict(steps=879338,decisions=8935,contacts=288,stopped=96,clear=130,deadlines=224,arrivals=0,boundary=0,missing=0)
    assert z['denom']==dict(pairs=32,starts=64,feasible=40,none=24,opposite=16,safe=61,unsafe=195,contacts=144,parked=48,early=154,late=41)
    assert z['upper']==19 and z['blocked_unsafe']==8 and z['blocked_safe']==40
    assert z['profiles']['brake']['lost_to_overlap']==19 and z['profiles']['drive']['lost_to_overlap']==2
    assert [z['metrics'][k]['retained'] for k in ('raw','numeric','event')]==[40,0,19]
    assert z['gain_ci']==[.4, 0.5454545454545454]
    b=read(out/'FIRST_BREACH.json')
    assert b['unique_starts']==6 and len(b['records'])==8
    assert all(v['closest_pedestrian']==2 and v['category']=='neither' and not v['contact'] for v in b['records'])
    assert sorted(v['fork_prefix_returns'][-1] for v in b['records'])==[0]*4+[6]*4
    assert fixed.sha(raw/'LOCAL_READBACK.json')=='0f464784494791ff7f83af7060ef84411af048a7b3d899960afb37230044ff9c'
    files={E/n for n in ('t975_event.py','t975_learning.py','t975_chain.sh','t975_report.py','t975_seal.py',
        't975_plot.py','t975_first_breach.py','t962_manuscript.py','t973_motion.py','t973_analysis.py','t973_learning.py',
        't971_learning.py','t970_analysis.py','t969_analysis.py','t968_analysis.py','t965_policy.py')}
    files.update([auth,D/'T975_EVENT_PROTOCOL.md',D/'T975_EVENT_SOURCES.md',D/'T975_EVENT_RESULTS.md',
        D/'T974_SEGMENT_RESULTS.md',D/'ACTOR_LOCAL_RISK_INTERFACE.md',D/'T975_EVENT.png',out/'CHECK.json',
        R/'t974_segment/LOCAL_READBACK.json',R/'t974_segment/review/RESULT.json',R/'t974_report/LOCAL_READBACK.json'])
    files.update(raw/n for n in ['LOCAL_READBACK.json','zero/RESULT.json','verify/RESULT.json',
        'measure/SAMPLING.json','measure/END.json','score/RESULT.json','audit/RESULT.json','confirm/RESULT.json',
        'predict/RESULT.json','review/RESULT.json','predict/GPU.json'])
    receipt=out/'LOCAL_READBACK.json'
    links=0
    for file in (D/'T975_EVENT_PROTOCOL.md',D/'T975_EVENT_SOURCES.md',D/'T975_EVENT_RESULTS.md'):
        for ref in re.findall(r'\]\(([^)\n]+)\)',file.read_text()):
            if ref.startswith('https://'):continue
            target=(file.parent/ref.split('#')[0]).resolve()
            assert target.is_relative_to(fixed.ROOT) and (target.is_file() or target==receipt),target
            if target!=receipt:files.add(target)
            links+=1
    for f in files:
        assert f.is_file() and f.stat().st_size>0 and f.resolve().is_relative_to(fixed.ROOT)
        if f.suffix=='.png' and f.name=='T975_EVENT.png':
            assert struct.unpack('>II',f.read_bytes()[16:24])==(2616,1588)
    size=sum(f.stat().st_size for f in set(raw.rglob('*'))|files if f.is_file())
    prev=sum(f.stat().st_size for name in ('t974_segment','t974_report') for f in (R/name).rglob('*') if f.is_file())
    assert size+2**20<448*2**20 and size+prev+2**20<2**30
    t.receipt(sorted(files),receipt);t.check_receipt(receipt)
    assert receipt.is_file()
    print('Files, links, bytes, SHA256',len(files),links,size,fixed.sha(receipt))


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(cal.resource());seal()


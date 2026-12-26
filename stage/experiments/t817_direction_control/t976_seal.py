"""Read all registered inputs and output receipts, then seal the report once."""
import fcntl, re, struct
from t976_report import E,R,D,raw,out,auth,read,cal,verify,t,fixed
from t976_order import audit
from t976_tables import table


def seal():
    r=read(out/'CHECK.json')
    p=read(raw/'review/RESULT.json')
    assert r==verify() and p['passed']==r['passed']
    assert read(out/'ORDER.json')==audit()
    from t976_cases import records
    cases=records()
    assert cases==read(out/'CASES.json')
    assert r['physical']==dict(steps=1760763,decisions=17901,contacts=576,stopped=192,clear=276,deadlines=448,arrivals=0,boundary=0,missing=0)
    assert len(read(raw/'LOCAL_READBACK.json')['members'])==7841 and r['pids_checked']==24
    assert fixed.sha(raw/'LOCAL_READBACK.json')=='f6a96cf6d8275c5ec36eed219f23eb7f35c9da862692fb05bf9ae2ea59474a3c'
    assert r['added']==['P103b','P119b'] and not r['lost'] and not r['passed']
    assert r['gain_ci']==[0.,.125] and p['valid']==10000
    assert [r['ceiling'][g]['upper'] for g in ('control','joint')]==[19,17]
    assert r['changes']['drive']['lost_separation']==['P112a','P122a']
    assert all(x['category']=='neither' and x['closest_pedestrian']==2 and not x['contact'] for x in r['unsafe_releases']['joint'])
    assert all(cases['records'][k]['second_person_rays']==[5,6,6] for k in ['P102b','P103b','P119b'])
    assert len(read(auth)['inputs'])==1508
    assert table(p) in (D/'T976_FEASIBLE_RESULTS.md').read_text()
    files={E/n for n in ('t976_feasible.py','t976_learning.py','t976_chain.sh','t976_report.py','t976_seal.py',
        't976_cases.py','t976_order.py','t976_plot.py','t976_tables.py','t962_manuscript.py','t971_rank.py','t971_analysis.py',
        't975_learning.py','t974_learning.py','t973_learning.py','t971_learning.py','t969_analysis.py',
        't968_analysis.py','t965_policy.py')}
    files.update([auth,D/'T976_FEASIBLE_PROTOCOL.md',D/'T976_FEASIBLE_SOURCES.md',D/'T976_FEASIBLE_RESULTS.md',
        D/'T975_EVENT_RESULTS.md',D/'ACTOR_LOCAL_RISK_INTERFACE.md',D/'T976_FEASIBLE.png',out/'CHECK.json',
        out/'ORDER.json',R/'t975_event/LOCAL_READBACK.json',R/'t975_report/LOCAL_READBACK.json'])
    files.update(raw/n for n in ['LOCAL_READBACK.json','zero/RESULT.json','verify/RESULT.json',
        'measure/SAMPLING.json','measure/END.json','score/RESULT.json','audit/RESULT.json','confirm/RESULT.json',
        'predict/RESULT.json','review/RESULT.json','predict/GPU.json'])
    receipt=out/'LOCAL_READBACK.json';links=0
    for f in (D/'T976_FEASIBLE_PROTOCOL.md',D/'T976_FEASIBLE_SOURCES.md',D/'T976_FEASIBLE_RESULTS.md'):
        for ref in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
            if ref.startswith(('https://','#')):continue
            target=(f.parent/ref.split('#')[0]).resolve()
            assert target.is_relative_to(fixed.ROOT) and (target.is_file() or target==receipt),target
            if target!=receipt:files.add(target)
            links+=1
    for f in files:
        assert f.is_file() and f.stat().st_size>0 and f.resolve().is_relative_to(fixed.ROOT)
        if f.name=='T976_FEASIBLE.png':
            assert struct.unpack('>II',f.read_bytes()[16:24])==(2744,1784)
    size=sum(f.stat().st_size for f in set(raw.rglob('*'))|files if f.is_file())
    assert size+2**20<2**30
    t.receipt(sorted(files),receipt);t.check_receipt(receipt)
    print('Files, links, bytes, SHA256',len(files),links,size,fixed.sha(receipt))


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(cal.resource());seal()


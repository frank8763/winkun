"""Post-exit evidence seal. Verify counts, raw inputs, figure, links and receipts."""
import re,struct,fcntl
from t979_evidence import OUT,AUTH,read,fixed,t,cal,TEST,E,R,D,REPORT,EXPECTED,s
from t979_tables import counts,paired,side,cases,ARMS
from t979_margin import record,table

def seal():
    d=read(REPORT/'DETAIL.json');a=s.end('audit')
    assert not list(OUT.rglob('FAIL*')) and fixed.sha(AUTH)==EXPECTED
    assert fixed.base.service.startticks(969133)!='37711412'
    for f,pid,tick,cpu in d['procs']:
        assert fixed.base.service.startticks(pid)!=str(tick) and read(OUT/f)['cpu']==cpu
    s.leases.verify_inputs(read(AUTH))
    assert d['support']==s.end('fit')['support']
    assert d['interaction']==a['analysis']['interaction']
    assert d['test']==a['test'] and d['train']==a['train']
    assert a['state']=='AUDIT_PASS' and a['analysis']['passed']==d['passed'] and a['analysis']['gate']==d['gate']
    assert a['physics']==d['physical'] and a['decisions']==d['decisions'] and a['missing']==0
    assert d['frames']==d['physical']+256 and a['cold_discarded']==24
    for group in TEST:
        assert a['analysis']['total'][group]=={k:v for k,v in d['metrics'][group].items() if k!='by_side'}
    assert d['raw_sha']==fixed.sha(OUT/'LOCAL_READBACK.json')
    for receipt in (OUT/'LOCAL_READBACK.json',R/'t978_report/LOCAL_READBACK.json',R/'t978_policy/LOCAL_READBACK.json'):
        t.check_receipt(receipt)
    content=(D/'T979_POLICY_RESULTS.md').read_text()
    for fn in (counts,paired,side,cases):assert fn(d) in content
    assert struct.unpack('>II',(D/'T979_MATCHED.png').read_bytes()[16:24])==(2832,1680)
    assert struct.unpack('>II',(D/'T979_EXPOSURE.png').read_bytes()[16:24])==(2832,1480)
    assert struct.unpack('>II',(D/'T979_CLEARANCE.png').read_bytes()[16:24])==(2712,1736)
    margins=read(REPORT/'MARGINS.json')
    assert record(d)==margins and table(margins) in content
    assert (len(d['procs']),d['physical'],d['decisions'],d['audit'],d['frames'],d['raw_files'])==(42,1297373,13100,14490,1297629,1932)
    assert d['gpu']['enabled'] and d['gpu']['frames']==1297629 and d['gpu']['bootstrap']==10000
    assert [d['sampling'][z]['samples'] for z in ('train','test')]==[1838,4103]
    assert sum(v['overlap_samples'] for v in d['sampling'].values())==0
    assert all(d[k][v]==0 for k in ['train','test'] for v in ['timeout','boundary','stopped'])
    assert all([d['rows'][k]['arms'][z]['code']=='R' for k in ['H06','H07','H11','H19','H22','H27'] for z in ARMS])
    assert all(d['metrics'][z]['rear']==6 for z in ARMS)
    for i,j in [(1,2),(3,4)]:
        assert all((r['arms'][ARMS[i]]['code']=='G')==(r['arms'][ARMS[j]]['code']=='G') for r in d['rows'].values())
    assert d['paired']['initial']['clear']['lost']==['H30']
    assert d['paired']['initial']['clear']['new']==['H12','H21','H24']
    assert d['paired']['ordinary_remaining']['goal']['new']==['H16']
    assert d['paired']['paired_reward']['goal']['lost']==['H25']
    assert d['paired']['initial']['first_negative'][0]==32
    assert [round(d['rows'][k]['arms'][ARMS[i]]['minimum_cm'],3) for k,i in [('H16',4),('H30',2),('H30',4)]]==[.666,5.120,4.853]
    for g,tgt in [('ordinary',[33,27,29,2,6,4,4,4,4,9,249404,2529,370]),('paired',[18,13,29,17,20,7,4,2,1,7,194959,1981,321])]:
        x=d['support'][g];m=d['mechanism']['training'][g]['totals'];h=x['physical']
        assert [h[k] for k in ['arrival','clear','front','rear']]+[x['rear']['unsafe']]+[len(x['rear'][k]) for k in ['roots','mixed','with_clear']]+[m['paired_solved'],m['direct_cost_contrast'],h['steps'],h['decisions'],m['prefix']['nonzero'][1]]==tgt
        assert m['rear_low_after_04s_echo']==m['low']
    z=d['mechanism']['first_packet'][ARMS[-1]]
    assert z['drive_up']==6 and [round(v,5) for v in z['median_abs']]==[.00148,.00141]
    assert {x['changed_beams'] for x in z['roots']}=={3,4}
    assert d['mechanism']['paired_observation']['same_initial']==0
    v=d['mechanism']['training']['paired']['totals']['prefix']
    assert v['changed']==1051 and v['sign_flips']==221
    assert [round(u[0],5) for u in v['bias_grad_task_front_rear']]==[.02911,.01094,-.00528]
    docs=list(D.glob('T979_*'))
    files=set([*docs,*E.glob('t979_*'),E/'t978_policy.py',E/'t965_policy.py',E/'t969_analysis.py',E/'t962_manuscript.py',
               OUT/'LOCAL_READBACK.json',REPORT/'DETAIL.json',REPORT/'MARGINS.json',R/'t978_report/LOCAL_READBACK.json'])
    files.update(OUT/k/'RESULT.json' for k in s.ROLES[:-1])
    files.update([OUT/r/'SAMPLING.json' for r in ('train','test')])
    receipt=REPORT/'LOCAL_READBACK.json'
    links=0
    for doc in docs:
        if doc.suffix!='.md':continue
        for link in re.findall(r'\]\(([^)\n]+)\)',doc.read_text()):
            if link.startswith(('http','#')):continue
            f=(doc.parent/link.split('#')[0]).resolve()
            if f!=receipt:files.add(f)
            links+=1
    for f in files:assert f.is_file() and f.stat().st_size and f.resolve().is_relative_to(fixed.ROOT),f
    total=sum(f.stat().st_size for f in set(OUT.rglob('*'))|files if f.is_file())
    assert total+2**20<read(AUTH)['bytes_max']
    t.receipt(sorted(files),receipt);t.check_receipt(receipt)
    print('SHA-256',fixed.sha(receipt),'files',len(files),'links',links,'bytes',total)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();seal()

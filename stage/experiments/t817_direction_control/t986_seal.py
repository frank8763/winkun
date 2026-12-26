"""Read back the finite study, its charts and its manuscript supplement."""
import fcntl,re
from pathlib import Path
from t986_trial import OUT,R,D,E,AUTH,s,src,t,fixed,read,write
from t986_errors import HERE
from t986_crosscheck import check
from t985_ledger import summary
RECEIPT=HERE/'LOCAL_READBACK.json'
PRIOR={src.OUT:'949a5f22faf9d415e49156366524ce12df9c2abe6d6661f0f585634f0a61887f',
       src.REPORT:'2e41ed79361478fcb816f3a6bda8fa826b9e8cba8de36f9fbcca4d6a85558409',
       OUT:'f48b5a756c4c07efb643e40a5f73156b8fa35ddac6957ea05fdc796ac7e6f771',
       R/'t986_report':'449592595150d2eef200cdc2fe0c9b7c05b026225682dbf26d63caed6a304d71'}

def verify():
    assert not s.cal.resource()['overlap']
    captures={}
    for p,h in PRIOR.items():
        f=p/'LOCAL_READBACK.json'
        assert fixed.sha(f)==h
        t.check_receipt(f)
        captures[p.name]=len(read(f)['members'])
    assert fixed.sha(AUTH)=='8380dc95306b07b64027dac94acb6b0670f5ff89d3410277fb610748b18afe99'
    assert fixed.sha(src.AUTH)==src.EXPECTED
    for p,n in ((src.AUTH,4658),(AUTH,8005)):
        data=read(p)
        assert len(data['inputs'])==n
        s.leases.verify_inputs(data)
    for folder,n,main,ticks in [(src.OUT,40,1005490,'38273944'),(OUT,2,1015224,'38363933')]:
        assert fixed.base.service.startticks(main)!=ticks
        starts=[read(f) for f in folder.rglob('START.json')]
        assert len(starts)==n and all(fixed.base.service.startticks(v['pid'])!=v['ticks'] for v in starts)
        assert not list(folder.rglob('FAIL*')) and not (folder/'STOP').exists()
    assert summary()==read(src.REPORT/'ISOLATION.json')
    assert read(HERE/'RECOUNT.json')==check()
    audit=read(OUT/'audit/RESULT.json')
    assert audit['comparison']['maximum']<1.e-7 and not audit['passed'] and audit['actor_updates']==0
    assert read(src.OUT/'audit/RESULT.json')['analysis']['support']['eligible']
    syn=read(HERE/'SYNTHETIC.json')
    assert all(z['gradient_norms']['commands']==0. for z in syn['controls'].values())
    assert syn['head_removal_bit_exact'] and syn['synthetic_only'] and syn['optimizer_steps']==0
    assert syn['controls']['difference']['gradient_norms']['memory']>0
    files={p/'LOCAL_READBACK.json' for p in PRIOR}
    files.update({HERE/(n+'.json') for n in ['ERRORS','DESCRIPTION','RECOUNT','SYNTHETIC']})
    files.update({E/(n+'.py') for n in ['t985_method_note','t986_errors','t986_figure','t986_crosscheck','t986_seal','t987_joint_interface','t986_memory','t965_policy']})
    links=0
    for name in ('T985_VISIBILITY_RESULTS','T986_MEMORY_RESULTS','NEXT_AFTER_T986','STAGE_MEMORY_RESULTS_EN_20261215'):
        f=D/(name+'.md')
        files.add(f)
        for item in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            ref=(D/item).resolve()
            assert ref.is_relative_to(fixed.ROOT)
            links+=1
            if ref!=RECEIPT:
                assert ref.is_file()
                files.add(ref)
    assert links==41 and RECEIPT not in files
    size=sum(f.stat().st_size for f in files)
    assert size+sum(f.stat().st_size for v in [OUT,R/'t986_report',HERE] for f in v.rglob('*') if f.is_file())<32*2**20
    assert sum(f.stat().st_size for v in [*PRIOR,HERE] for f in v.rglob('*') if f.is_file())+size<2**30
    if not RECEIPT.exists():t.receipt(sorted(files),RECEIPT)
    t.check_receipt(RECEIPT)
    assert {fixed.ROOT/v['path'] for v in read(RECEIPT)['members']}==files
    print(captures,len(files),links,fixed.sha(RECEIPT),size,flush=True)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify()

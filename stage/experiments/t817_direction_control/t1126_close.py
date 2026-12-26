"""Read back T1126 artifacts and provenance before publishing its status entry."""
import hashlib,os,re,subprocess,json,time
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image
import t1091_r1_exporter as x
O=x.RUNS/'t1126_prefix';S=x.RUNS/'t1124_two'
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def seal(g):
    old=status.read_bytes()
    excerpt=O/'STATUS_ENTRY.md';report=x.DOC/'T1126_PREFIX_REPORT.md'
    assert b'T1126 ' not in old[:1000] and b'T1126 ' in excerpt.read_bytes()[:65]
    assert not (O/'SHA256.txt').exists() and not (O/'LOCAL_READBACK.json').exists()
    assert [p.name for p in O.glob('*FAIL*')]==['SEAL_FAIL_1797593039541651479.json']
    correction=x.read(O/'RECOVERY.json')
    for k,h in correction['pins'].items():assert x.sha(x.ROOT/k)==h
    assert x.read(O/'START.json')['registration']==x.sha(O/'REGISTRATION.json')
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    retired=set();calls=0
    for p in O.glob('*.json'):
        record=x.read(p)
        if 'pid' not in record:continue
        pid,t=int(record['pid']),int(record['ticks'])
        assert record['cpu']==[14]
        f=Path(f'/proc/{pid}/stat')
        if f.exists():assert int(f.read_text().rsplit(')',1)[1].split()[19])!=t
        retired.add((pid,t))
        assert record.get('actor_updates',0)==0 and record.get('physics',0)==0
        stats=record.get('resources',record.get('resource'))
        if stats:
            v=stats.get('cpu_guard',stats)
            assert v['elapsed_s']<=210 and v['cpu']==14
            calls+=v['samples']
    assert len(retired)==9,retired
    main=x.read(O/'RESULT.json');ind=x.read(O/'INDEPENDENT.json')
    assert main['old_ticks']==ind['old_ticks']==100393 and main['frames']==ind['frames']==1014
    assert main['common_pose_steps']==ind['common_pose_steps']==46254 and ind['common_geometry_steps']==8442
    assert main['reg_sha']==x.sha(O/'REGISTRATION.json') and main['case_sha']==x.sha(O/'CASES.json')
    assert ind['status']=='PASS_RECOMPUTATION' and ind['max_abs_error']<1e-8
    for k,h in ind['sha'].items():assert x.sha(O/k)==h
    for n,h in ind['pose_archive_sha'].items():assert x.sha(O/(n+'.npz'))==h
    val=x.read(O/'ATTR.json');audit=x.read(O/'ATTR_INDEPENDENT.json')
    assert val['array_sha']==x.sha(O/'ATTR_ARRAYS.npz') and audit['result_sha']==x.sha(O/'ATTR.json')
    assert audit['status']=='PASS_EDGE_RECOMPUTATION' and audit['max_abs_error_mm']<1e-8 and audit['subsets']==12160
    assert val['times']==audit['times']==1520 and val['raw_rows']==audit['rows']==25200
    a=main['groups']['all']
    assert a['paired_safe']==[0,5,4,23] and a['L']['gate']==a['H']['gate']=='FAIL'
    assert a['L']['rear_to_front']==8 and a['L']['rear_to_safe']==2 and a['L']['lost']==2 and a['L']['new_hit']==4
    assert main['rankings']['unhit']['delta_G']==[3,0,9] and main['rankings']['safe']['delta_G']==[4,0,5]
    assert len(main['speed_pairs'])==16 and not any(v['unique_swap'] for v in main['speed_pairs'].values())
    assert sum(v['G']=='flip' for v in main['speed_pairs'].values())==1
    assert len(val['groups'])==2 and sum(v['steps'] for v in val['groups'].values())==4179
    assert [round(val['groups'][str(j)]['early_medians'][4],2) for j in (0,1)]==[-7.67,7.34]
    assert val['groups']['0']['inside_but_unsafe']==183 and val['groups']['1']['outside_but_safe']==245
    assert sum(v['unresolved'] for v in val['groups'].values())==46
    fig=x.read(O/'FIGURE.json')
    assert fig['png']==x.sha(O/'prefix.png') and fig['svg']==x.sha(O/'prefix.svg') and fig['source']==x.sha(x.HERE/'t1126_figure.py')
    with Image.open(O/'prefix.png') as im:
        assert list(im.size)==fig['size']
        im.verify()
    assert ElementTree.parse(O/'prefix.svg').getroot().tag.endswith('svg')
    files={p for p in O.rglob('*') if p.is_file()}|set(x.HERE.glob('t1126_*'))|set(x.DOC.glob('T1126_*'))
    local=set(files)
    assert len(list(O.glob('*.npz')))==33
    for p in (O/'REGISTRATION.json',O/'ATTR_PLAN.json'):
        for rel,h in x.read(p)['pins'].items():
            g.check()
            t=x.ROOT/rel
            assert t.is_file() and t.resolve().is_relative_to(x.ROOT) and x.sha(t)==h
            files.add(t)
    for item in ['ticks.jsonl.gz','decisions.jsonl','DONE.json']:assert len([p for p in files if p.name==item])==64
    links=[]
    for p in [report,excerpt,x.DOC/'T1126_PREFIX_PROTOCOL.md',x.DOC/'T1126_POSE_NOTE.md']:
        base=status.parent if p==excerpt else p.parent
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            f=(base/ref).resolve()
            assert f.is_relative_to(x.ROOT)
            links.append(f)
            if f in (O/'SHA256.txt',O/'LOCAL_READBACK.json'):continue
            assert f.exists(),f
            if f.is_file():files.add(f)
    assert all(p.is_file() and p.resolve().is_relative_to(x.ROOT) for p in files)
    g.check(True)
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().split()
    assert str(main['pid']) not in gpu and str(val['pid']) not in gpu
    listing=O/'SHA256.txt'
    lines=[]
    for p in sorted(files):
        g.check()
        lines.append(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    with listing.open('x') as f:f.writelines(lines)
    assert len(lines)==len(set(lines))==len(files)
    for row in listing.read_text().splitlines():
        g.check()
        h,rel=row.split('  ',1)
        d=hashlib.sha256()
        with (x.ROOT/rel).open('rb') as f:
            while b:=f.read(131072):d.update(b)
        assert d.hexdigest()==h,rel
    volume=sum(p.stat().st_size for p in local)+listing.stat().st_size+excerpt.stat().st_size
    assert volume+65536<32*2**20
    receipt=O/'LOCAL_READBACK.json'
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',initial_seal='FAILED_BEFORE_LISTING',continuation='metadata only, no analysis repeated',decision='NO-GO',sha256_list=x.sha(listing),files=len(files),local_files_before_listing=len(local),
       bytes_before_receipt_including_code_docs_status=volume,byte_budget=32*2**20,links=len(links),report_sha=x.sha(report),
       status_entry_sha=x.sha(excerpt),old_ticks_each=main['old_ticks'],old_episodes=64,static_pose_calls_each=0,physics_added=0,attr_old_ticks_each=val['raw_rows'],attribution_times=1520,paired_steps=46254,engineering='FAIL',
       gpu_remaining_compute_processes=len(gpu),guard_samples_before_seal=calls,retired=sorted(retired),resource=g.stats(),**x.identity(),**x.BASE))
    with (O/'RECEIPT.sha256').open('x') as f:
        for p in [listing,receipt]:f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    assert x.read(receipt)['sha256_list']==x.sha(listing) and all(t.exists() for t in links)
    tmp=O/'status.publish'
    with tmp.open('xb') as f:
        f.write(excerpt.read_bytes()+old)
        f.flush();os.fsync(f.fileno())
    tmp.chmod(status.stat().st_mode & 0o777)
    assert status.read_bytes()==old
    os.replace(tmp,status)
    assert status.read_bytes()==excerpt.read_bytes()+old
    print(len(files),len(links),volume,len(retired))
if __name__=='__main__':
    with x.locked():
        try:seal(x.Guard())
        except BaseException:
            x.write(O/f'SEAL_FAIL_{time.time_ns()}.json',dict(error=__import__('traceback').format_exc(),**x.identity(),**x.BASE))
            raise

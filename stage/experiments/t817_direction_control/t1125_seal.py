"""Read back T1125 artifacts and provenance before publishing its status entry."""
import hashlib,os,re,subprocess,json,time
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image
import t1091_r1_exporter as x
O=x.RUNS/'t1125_shift';S=x.RUNS/'t1124_two'
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def seal(g):
    old=status.read_bytes()
    excerpt=O/'STATUS_ENTRY.md';report=x.DOC/'T1125_SHIFT_REPORT.md'
    assert b'T1125 ' not in old[:1000] and b'T1125 ' in excerpt.read_bytes()[:65]
    assert not (O/'SHA256.txt').exists() and not list(O.glob('*FAIL*'))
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
        stats=record.get('resources',record.get('resource',record.get('registration')))
        if stats:
            v=stats.get('cpu_guard',stats)
            assert v['elapsed_s']<=210 and v['cpu']==14
            calls+=v['samples']
    assert len(retired)==7,retired
    main=x.read(O/'RESULT.json');ind=x.read(O/'INDEPENDENT.json')
    assert main['static_calls']==ind['static_calls']==ind['valid_zero_checks']==10498 and main['raw_ticks']==ind['read_ticks']==28923
    assert main['prereg_sha']==x.sha(O/'REGISTRATION.json') and ind['main_sha']==x.sha(O/'RESULT.json')
    assert ind['status']=='PASS_INDEPENDENT_RECOMPUTATION' and ind['zero_contradictions']==0 and ind['max_error_m']<1.e-8
    for n,h in ind['step_files'].items():assert x.sha(O/(n+'.npz'))==h
    cross=x.read(O/'CROSS.json');ind2=x.read(O/'CROSS_INDEPENDENT.json')
    assert cross['plan']==x.sha(O/'CROSS_PLAN.json') and ind2['source_sha']==x.sha(O/'CROSS.json')
    assert ind2['status']=='PASS_FORWARD_REACHABILITY' and ind2['max_error_mps']<1.e-8
    assert cross['overlap']['n']==662 and cross['union']['n']==738
    assert cross['overlap']['necessary']['constant_deficit_m']>.0059 and cross['overlap']['sufficient']['pointwise_empty']==0
    assert cross['union']['necessary']['rate']['600']['peak']/cross['union']['sufficient']['rate']['400']['peak']>2.20
    assert cross['groups']['narrow']['by_mode']['signed']['counts']==[4658,831,35,0]
    assert cross['groups']['wide']['by_mode']['forward']['constant_feasible']==6
    assert cross['groups']['front']['complete']==0
    fig=x.read(O/'FIGURE.json')
    assert fig['png']==x.sha(O/'shift.png') and fig['svg']==x.sha(O/'shift.svg') and fig['source']==x.sha(x.HERE/'t1125_figure.py')
    with Image.open(O/'shift.png') as im:
        assert list(im.size)==fig['size']
        im.verify()
    assert ElementTree.parse(O/'shift.svg').getroot().tag.endswith('svg')
    files={p for p in O.rglob('*') if p.is_file()}|set(x.HERE.glob('t1125_*'))|set(x.DOC.glob('T1125_*'))
    local=set(files)
    assert len(list(O.glob('*.npz')))==18
    for p in (O/'REGISTRATION.json',O/'CROSS_PLAN.json'):
        for rel,h in x.read(p)['pins'].items():
            g.check()
            t=x.ROOT/rel
            assert t.is_file() and t.resolve().is_relative_to(x.ROOT) and x.sha(t)==h
            files.add(t)
    assert len([p for p in files if p.name=='ticks.jsonl.gz'])==18
    links=[]
    for p in [report,excerpt,x.DOC/'T1125_SHIFT_PROTOCOL.md',x.DOC/'T1125_SHIFT_CROSS_NOTE.md']:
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
    assert str(main['pid']) not in gpu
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
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',decision='NO-GO',sha256_list=x.sha(listing),files=len(files),local_files_before_listing=len(local),
       bytes_before_receipt_including_code_docs_status=volume,byte_budget=32*2**20,links=len(links),report_sha=x.sha(report),
       status_entry_sha=x.sha(excerpt),old_ticks_each=main['raw_ticks'],static_pose_calls_each=main['static_calls'],old_episodes=18,physics_added=0,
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

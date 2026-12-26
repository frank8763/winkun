"""One-time local T1124 seal. Publish the status excerpt only after all evidence reads back."""
import hashlib,os,re,subprocess
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1124_two'
A=O/'analysis'
U=x.DOC/'T1124_TWO_AUTH.json'
status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def seal(g):
    assert not (O/'SHA256.txt').exists()
    verified=x.read(A/'VERIFIED.json')
    assert verified['status']=='PASS'
    r=x.read(A/'RESULT.json');i=x.read(A/'INDEPENDENT.json')
    assert r['engineering']==i['engineering']=='FAIL' and i['status']=='PASS_RECOMPUTATION'
    assert r['actor_updates']==i['actor_updates']==0
    assert subprocess.check_output(['systemctl','--user','show','stage-t1124-two.service','-p','ActiveState','--value'],text=True).strip()=='inactive'
    retired=verified['retired']+[[verified['pid'],verified['ticks']]]
    for p,t in retired:
        f=Path('/proc')/str(p)/'stat'
        if f.exists():assert int(f.read_text().rsplit(')',1)[1].split()[19])!=t
    report=x.DOC/'T1124_TWO_REPORT.md';entry=O/'STATUS_ENTRY.md'
    old=status.read_bytes()
    assert b'T1124 ' not in old[:300] and b'T1124 ' in entry.read_bytes()[:100]
    files={p for p in O.rglob('*') if p.is_file()}|set(x.HERE.glob('t1124_*'))|set(x.DOC.glob('T1124_*'))
    local=set(files)
    refs=[(U,'pins'),(O/'REGISTRATION.json','sources'),(O/'cold/AUTH.json','pins'),(A/'PLAN.json','inputs')]
    for src,key in refs:
        for rel,h in x.read(src)[key].items():
            g.check()
            p=x.ROOT/rel
            assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,rel
            files.add(p)
    links=[]
    for p,base in [(entry,status.parent),(report,report.parent)]:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            target=(base/link).resolve()
            assert target.is_relative_to(x.ROOT)
            links.append(target)
            if target in (O/'SHA256.txt',O/'LOCAL_READBACK.json'):continue
            assert target.exists(),link
            if target.is_file():files.add(target)
    for p in files:
        assert p.is_file() and p.resolve().is_relative_to(x.ROOT)
    assert len(list((O/'physical').glob('slot*/*-B*/ticks.jsonl.gz')))==64
    assert len([p for p in files if p.name=='ticks.jsonl.gz' and 't1111_early' in p.parts])==64
    assert len([p for p in files if p.name=='ticks.jsonl.gz' and 't1124_two' in p.parts])==64
    listing=O/'SHA256.txt'
    lines=[]
    for p in sorted(files):
        g.check()
        lines.append(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    with listing.open('x') as f:f.writelines(lines)
    assert len(lines)==len(set(lines))
    for line in listing.read_text().splitlines():
        g.check()
        h,key=line.split('  ',1)
        with (x.ROOT/key).open('rb') as f:
            digest=hashlib.sha256()
            while buf:=f.read(262144):digest.update(buf)
        assert digest.hexdigest()==h,key
    added=sum(p.stat().st_size for p in local)+listing.stat().st_size+entry.stat().st_size
    assert added+65536<x.read(U)['bytes_limit']
    receipt=O/'LOCAL_READBACK.json'
    x.write(receipt,dict(status='PASS_LOCAL_READBACK',files=len(files),local_files_before_listing=len(local),
        sha256_list=x.sha(listing),new_bytes_before_receipt_including_code_docs_status=added,bytes_limit=128*2**20,
        actor_gate='NO-GO',engineering='FAIL',new_episodes=64,steps=i['new_steps'],step_cap=115200,old_reused_episodes=64,
        service_exit=0,retired_pid_startticks=retired,links=len(links),report_sha=x.sha(report),status_entry_sha=x.sha(entry),
        resource=g.stats(),**x.identity(),**x.BASE))
    assert x.read(receipt)['sha256_list']==x.sha(listing)
    with (O/'RECEIPT.sha256').open('x') as f:
        for p in (receipt,listing):f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    assert all(p.exists() for p in links)
    assert status.read_bytes()==old
    tmp=O/'status.publish'
    with tmp.open('xb') as f:
        f.write(entry.read_bytes()+old)
        f.flush();os.fsync(f.fileno())
    tmp.chmod(status.stat().st_mode & 0o777)
    assert status.read_bytes()==old
    os.replace(tmp,status)
    assert status.read_bytes()==entry.read_bytes()+old
    print(len(files),len(links),added,receipt)
if __name__=='__main__':
    with x.locked():seal(x.Guard())

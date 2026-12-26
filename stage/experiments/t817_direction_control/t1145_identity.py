"""T1145 metadata amendment. Never write a pre-existing run artifact."""
from t1145_io import x,O,E,D,R,BASE,STATUS,PRIOR,services,rel,retired,get,verify
import os,sys,subprocess,datetime,hashlib,time,traceback,fcntl,re
from contextlib import ExitStack
CURRENT='90a024049d8afadec91bdc83995824fc82fc069927ec1e52e03f73ebfc71bd3c'
OLD='2b88cd6b992497d6a6a268ef81e55b51c3b2e18098036a0613b4e5c8ce312096'
NOTE=D/'T1145_IDENTITY_CORRECTION.md'
PLAN=O/'IDENTITY_PLAN.json';AUDIT=O/'IDENTITY_AUDIT.json'
ENTRY="**T1145 退出身份更正。后续须用 R1 读回与收据。** [更正说明](day_20261206/global_static_fixed_panel/T1145_IDENTITY_CORRECTION.md) · [退出独审](../runs/t817_direction_control/t1145_hazard/IDENTITY_AUDIT.json) · [R1 读回](../runs/t817_direction_control/t1145_hazard/LOCAL_READBACK_R1.json) · [R1 收据](../runs/t817_direction_control/t1145_hazard/RECEIPT_R1.sha256) · [科学报告](day_20261206/global_static_fixed_panel/T1145_HAZARD_REPORT.md) · [科学独审](../runs/t817_direction_control/t1145_hazard/INDEPENDENT.json)\n\n首版收尾在核对动作对子时复用变量，误将两个轨迹编号写入 retired。原件全部保留。已从七份顶层记录复原五个身份并独立核退，首版 CLOSE_PLAN 和 LOCAL_READBACK 的 retired 字段作废。接续仅更正元数据，数值未重跑。下一候选仍按下条核验原窗连续净空能否区分 28 对终局分化。Actor NO-GO，远端未核。\n\n"
def guard(g):
    g.check(True);assert time.monotonic()-g.start<120 and x.sha(STATUS)==CURRENT
    assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1145_FAIL*'))
    assert not (O/'RECEIPT_R1.sha256').exists() and x.sha(O/'RECEIPT.sha256')==OLD
def run(fn):
    with x.locked(),ExitStack() as stack:
        lock=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();guard(g)
        try:fn(g)
        except BaseException:
            x.write(O/('T1145_FAIL_'+str(time.time_ns())+'.json'),dict(phase=fn.__name__,trace=traceback.format_exc(),**BASE,**x.identity()))
            raise
def identities():
    stages='REGISTRATION START RESULT AUDIT_START INDEPENDENT CLOSE_PLAN LOCAL_READBACK'.split()
    records={s:retired(get(s)) for s in stages}
    assert records['START']==records['RESULT'] and records['AUDIT_START']==records['INDEPENDENT']
    good=sorted({tuple(v) for v in records.values()})
    assert len(good)==5 and all(type(i)==int and i>0 for pair in good for i in pair)
    return [list(q) for q in good]
def plan(g):
    assert not PLAN.exists() and not AUDIT.exists()
    book=O/'SHA256.txt';assert x.sha(book)=='3d39c7cea5110202e9df75ae0f62b264b49bc1e13c485aad38ab960c56106cdc'
    assert x.sha(O/'LOCAL_READBACK.json')=='a28ab0f1fae5f09e25e8a1e49a1ed817d10b9eae7d41e1e470d98e761cee706e'
    pins={s[66:]:s[:64] for s in book.read_text().splitlines()};assert len(pins)==2233
    for f in [O/'RECEIPT.sha256',O/'LOCAL_READBACK.json',book,NOTE,E/'t1145_identity.py',E/'t1145_identity_audit.py']:
        pins[rel(f)]=x.sha(f)
    verify(pins,g)
    wrong=get('CLOSE_PLAN')['retired'];assert [''.join(q) for q in wrong]==['T1097-F0062-V1-B1','T1097-F0062-V1-B8']
    assert get('LOCAL_READBACK')['retired']==wrong+[retired(get('CLOSE_PLAN'))]
    guard(g);x.write(PLAN,dict(fault='Postcheck ValueError: too many values to unpack (expected 2). The retired list was shadowed by episode identifiers in t1145_seal.py:50.',
        affected=['CLOSE_PLAN.retired','LOCAL_READBACK.retired'],pins=pins,original_exits=identities(),seconds=120,budget=32*2**20,
        status_before=CURRENT,scientific_repeats=0,resources=g.stats(),**BASE,**x.identity()))
    print('identity plan',x.sha(PLAN))
def ledger(f,entries):
    with f.open('x') as h:
        for k,v in sorted(entries.items()):h.write(v+'  '+k+'\n')
        h.flush();os.fsync(h.fileno())
    subprocess.run(['sha256sum','--quiet','-c',str(f)],cwd=x.ROOT,check=True,timeout=45)
def seal(g):
    a=x.read(AUDIT);p=x.read(PLAN)
    assert a['status']=='PASS_IDENTITY_AUDIT' and a['plan']==x.sha(PLAN) and a['original_exits']==p['original_exits']==identities()
    fixed=sorted(p['original_exits']+[retired(a),retired(p)])
    assert len({tuple(v) for v in fixed})==7 and all(len(v)==2 and all(type(t)==int for t in v) for v in fixed)
    for pid,ticks in get('REGISTRATION')['retired_predecessors']:retired(dict(pid=pid,ticks=ticks))
    pins=p['pins'];verify(pins,g)
    for dest,body in [(D,NOTE.read_text()),(STATUS.parent,ENTRY)]:
        for link in re.findall(r'\]\(([^)]+)\)',body):
            f=(dest/link).resolve();assert f.is_relative_to(x.ROOT) and (f.is_file() or f in [O/s for s in ('LOCAL_READBACK_R1.json','SHA256_R1.txt','RECEIPT_R1.sha256')])
    old=STATUS.read_bytes();head=(datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY).encode()
    assert hashlib.sha256(old).hexdigest()==CURRENT and old.startswith((O/'STATUS_ENTRY.md').read_bytes())
    entry=O/'STATUS_ENTRY_R1.md'
    with entry.open('xb') as f:f.write(head)
    for f in [entry,PLAN,AUDIT]:pins[rel(f)]=x.sha(f)
    assert all(rel(f) in pins for f in [*O.iterdir(),*E.glob('t1145*'),*D.glob('T1145*')] if f.is_file())
    guard(g);book=O/'SHA256_R1.txt';ledger(book,pins)
    used=sum(f.stat().st_size for f in [*O.iterdir(),*D.glob('T1145*'),*E.glob('t1145*')] if f.is_file())
    assert used+len(head)+2*len(old)+65536<32*2**20
    before=get('LOCAL_READBACK');record=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',revision='R1 metadata only',
        supersedes=p['affected'],retired=fixed,identity_audit=a['status'],audit=before['audit'],files=len(pins),sha256_list=x.sha(book),
        status_before=CURRENT,status_after=hashlib.sha256(head+old).hexdigest(),original_receipt=OLD,gates=before['gates'],
        bytes_before_receipt=used,budget=32*2**20,scientific_repeats=0,resources=g.stats(),**x.identity(),**BASE)
    ack=O/'LOCAL_READBACK_R1.json';x.write(ack,record);assert x.read(ack)==record and record['retired']==fixed
    guard(g);services()
    receipt=O/'RECEIPT_R1.sha256';ledger(receipt,{rel(f):x.sha(f) for f in [book,ack]})
    tmp=O/'STATUS_R1.tmp'
    with tmp.open('xb') as h:h.write(head+old);h.flush();os.fsync(h.fileno())
    assert x.sha(tmp)==record['status_after'] and x.sha(STATUS)==CURRENT and not (O/'STOP').exists()
    g.check(True);assert time.monotonic()-g.start<120
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==head+old
    print('identity R1',len(pins),fixed,x.sha(receipt),x.sha(STATUS))
if __name__=='__main__':run(dict(plan=plan,seal=seal)[sys.argv[1]])

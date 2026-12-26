"""Complete a separate read-only audit. Never write inside the failed physical service."""
import fcntl
import os
import sys
import time
import traceback
import shutil

from t1073_ledger import OUT, AUTH, ALT, D, R, ledger, reconstruct, read, guard, _sha, _retired, s
from t1071_reader import E, ROOT, t, write, fixed, IdleGPU, confirm, workers
from t1071_review import equal
import t1071_stats as stats

s.pilot.OUT=OUT
s.pilot.AUTH=AUTH
REG=D/'T1073_READONLY_AUTHORIZATION.json'
PRE=D/'T1073_READONLY_PROTOCOL.md'
STAGES=['read','matrix','scalar','recount','close']
FILES=[PRE,E/'t1073_offline.py',E/'t1073_ledger.py',E/'t1073_offline.sh',
       E/'t1071_reader.py',E/'t1071_stats.py',E/'t990_confirm.py',E/'t1071_review.py',
       E/'t1073_review.py',E/'t1073_trial.py',E/'t1073_replay.py',E/'t1073_chain.sh']
EXTRA=('frozen','direct','shadow','original','straight')


def original_check():
    assert _sha(AUTH)=='87850af365dbe76eac21369f696a7b4a1578a7f1d6a839f6b899b1303ee6b418'
    spec=read(AUTH)
    assert _retired(spec['service_pid'],spec['service_ticks'])
    assert set(OUT.rglob('FAIL*'))=={OUT/'audit/FAILED.json', OUT/'FAILURE_audit.json'}
    assert not any((OUT/k).exists() for k in ['STOP','LOCAL_READBACK.json','read','matrix','scalar','recount','audit/RESULT.json'])
    for name,sha in [('FAILURE_audit.json','12b27d7c905b2dee058a2a337e8b63b09084eca50d3e611fc52af5ef3fdeb9ab'),
        ('audit/FAILED.json','4375f2307185c560e051eee419c1ae3f4caed3b12dc71c9348d1680144066a84'),
        ('score/RESULT.json','7f4166c3b5e21664f421e31580ceac7b1ecdd7ad892d369da60400871b64eb78'),
        ('review/RESULT.json','a091d643cd564bf2c4198dd2bed20e9d35fee7b66a8bbb0592d66c8b9e3469bd'),
        ('FORECAST.json','2ec9a5fdab511eec04e58af37d9c7e4944e6d5ceed61b1d23746026f3237595b')]:
        assert _sha(OUT/name)==sha
    starts=list(OUT.rglob('START.json'))
    assert len(starts)==61
    for f in starts:
        v=read(f)
        assert v['auth']==_sha(AUTH) and _retired(v['pid'],v['ticks'])
        if f.parent!=OUT/'audit':
            assert read(f.parent/'END.json')['state']=='PASS'
    assert s.end('seal')['sha']==_sha(OUT/'FORECAST.json')
    assert (OUT/'FORECAST.json').stat().st_mtime_ns <= (OUT/'seal/END.json').stat().st_mtime_ns < (OUT/'score/START.json').stat().st_mtime_ns
    assert read(OUT/'FORECAST.json')['pair_sha']==spec['pair_sha']==_sha(R/'t1072_pair/FROZEN.json')
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ['center','measure','sequence']}
    return logs


def register(dry):
    assert not ALT.exists() and not REG.exists()
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert shutil.disk_usage(R).free>41*2**30
    original_check()
    s.leases.verify_inputs(read(AUTH))
    paths=[AUTH,*sorted(f for f in OUT.rglob('*') if f.is_file())]
    assert sum(p.stat().st_size for p in paths)<450*2**20
    for p in FILES:assert p.is_file()
    if dry:return
    ALT.mkdir()
    t.receipt(paths,ALT/'ORIGINALS.json')
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(REG,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs={str(p.relative_to(ROOT)):_sha(p) for p in FILES+[AUTH,ALT/'ORIGINALS.json']},
        roles=STAGES,seconds=900,bytes_max=8*2**20,actor_updates=0,physics=0,fit=0,
        original_service='FAILED_AUDIT_LEDGER',read_only=True))


def end(role):
    folder=ALT/role
    stamp=read(folder/'START.json')
    assert stamp['auth']==_sha(REG) and _retired(stamp['pid'],stamp['ticks'])
    assert read(folder/'END.json')['sha']==_sha(folder/'RESULT.json')
    return read(folder/'RESULT.json')


def physical():
    score=s.end('score')
    rev=s.end('review')
    assert rev['sha']==_sha(OUT/'score/RESULT.json') and rev['geometry']>0
    assert all(_sha(OUT/k/'RESULT.json')==v for k,v in score['raw'].items())
    totals=score['analysis']['totals']
    assert totals==rev['counts'] and totals['n']==len(score['rows'])==256
    assert totals['steps']<=read(AUTH)['maximum'] and s.end('matched')['clones']==0
    return dict(state='OFFLINE_PHYSICAL_VERIFIED',analysis=score['analysis'],totals=totals,
                missing=0,geometry=rev['geometry'],score_sha=rev['sha'])


def execute(role):
    guard()
    spec=read(AUTH)
    p=read(OUT/'FORECAST.json')
    assert p['cold_sha']==_sha(OUT/'cold_forecast/RESULT.json')
    if role=='read':
        equal(p['rows'],s.end('cold_forecast'))
        assert s.end('vector_forecast')==p['rows']
        return reconstruct(spec,p['rows'],physical())
    raw=end('read')
    def view(rows,k):return [v | v.get(k,{}) for v in rows]
    if role=='matrix':
        with (R.parent/'.stage_gpu.lock').open('rb') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:gpu=None
            else:gpu=IdleGPU()
            return dict(result=stats.vector(raw,p['rows'],gpu),
                extra={k:stats.vector(raw,view(p['rows'],k)) for k in EXTRA},
                gpu=gpu.meta if gpu else dict(enabled=False,reason='busy'))
    if role=='scalar':
        cold=s.end('cold_forecast')
        return dict(result=stats.scalar(raw,cold),extra={k:stats.scalar(raw,view(cold,k)) for k in EXTRA})
    assert role=='recount'
    a=end('matrix');b=end('scalar')
    confirm(a['result'],b['result']);confirm(a['extra'],b['extra'])
    z=b['result'];gates=stats.gates(z)
    assert gates==stats.gates(a['result'])
    gates['a_preserved']=all(v['calibrated'][1]==v['frozen']['calibrated'][1] for v in p['rows'])
    assert spec['indices']==[[i,i+2] for i in range(64) if i%4<2] and spec['threshold_m']==.05
    assert spec['fold']==3 and spec['policy_indices']==[[i,i+4] for i in range(64) if i%8<4]
    assert spec['buffer_sha']==p['buffer_sha']==_sha(R/'t1065_cal/BUFFER.json')
    assert spec['pose_sha']==p['pose_sha']==_sha(R/'t1067_pose/FROZEN.json')
    assert p['aux_sha']==_sha(R/'t1069_align/calibrate/RESULT.json')
    ph=physical()
    return dict(state='OFFLINE_AUDIT_PASS',original_state='FAILED_AUDIT_LEDGER',ledger=original_check(),
        gpu=a['gpu'],strict=all(gates.values()),gates=gates,stats=z,extra=b['extra'],totals=ph['totals'],
        by_arm=ph['analysis']['by_arm'],geometry=ph['geometry'],actor_updates=0,fit=0,missing=0,additional_steps=0)


def main(role):
    guard()
    if role in ('dry','register'):return register(role=='dry')
    reg=read(REG)
    assert int(os.environ['STAGE_SERVICE_PID'])==reg['service_pid'] and not _retired(reg['service_pid'],reg['service_ticks'])
    assert role in STAGES and time.time_ns()-reg['start_ns'] < 900e9
    assert not (ALT/role).exists() and not list(ALT.glob('FAIL*')) and not (ALT/'LOCAL_READBACK.json').exists()
    s.leases.verify_inputs(reg)
    t.check_receipt(ALT/'ORIGINALS.json')
    if role!='read':end(STAGES[STAGES.index(role)-1])
    if role=='close':
        assert end('recount')['state']=='OFFLINE_AUDIT_PASS'
        files=FILES+[REG,*sorted(f for f in ALT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<reg['bytes_max']-2**20
        t.receipt(files,ALT/'LOCAL_READBACK.json')
        return
    target=ALT/role
    target.mkdir()
    write(target/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=_sha(REG)))
    write(target/'RESULT.json',execute(role))
    write(target/'END.json',dict(sha=_sha(target/'RESULT.json'),state='PASS'))


if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1]
        try:
            main(role)
            print(role,'PASS',flush=True)
        except BaseException:
            if role!='dry' and ALT.exists() and not (ALT/'LOCAL_READBACK.json').exists():
                write(ALT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
            raise


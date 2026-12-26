"""One CPU-only, non-training follow-up with independently reconstructed labels."""
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

import t998_trial as source
from t998_trial import D, E, R, base, fixed, read, s, src, t, write
import t999_trial as archived
import t1000_head_check as check
import t1000_head_fixture as fixture

AUTH = D/'T1000_HEAD_CHECK_AUTHORIZATION.json'
OUT = R/'t1000_head_check'
PREFLIGHT = R/'t1000_head_preflight'
PROTOCOL = D/'T1000_HEAD_CHECK_PROTOCOL.md'
JOINT = R/'t997_evidence/LOCAL_READBACK.json'
FAILURE = R/'t999_failure_receipt/LOCAL_READBACK.json'
FORECAST = source.OUT/'estimate/RESULT.json'
FILES = [
    Path(__file__).resolve(), Path(check.__file__), Path(fixture.__file__),
    PROTOCOL, E/'t1000_head_chain.sh', E/'t999_head.py', E/'t996_trace.py',
]


def isolation():
    assert os.sched_getaffinity(0)=={14}
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    assert s.workers.topology()==s.smt.topology()
    assert s.workers._resources()[0]==s.workers.CORES


def guard():
    deadline = time.monotonic()+120
    assert os.sched_getaffinity(0)=={14}
    while s.workers._resources()[0]!=s.workers.CORES:
        assert time.monotonic()<deadline
        time.sleep(.5)
    s.guard()


def preflight():
    isolation()
    assert not PREFLIGHT.exists() and not AUTH.exists() and not OUT.exists()
    PREFLIGHT.mkdir()
    result = fixture.exercise(PREFLIGHT,write,read,guard)
    write(PREFLIGHT/'RESULT.json',result)
    files = [*FILES,*sorted(p for p in PREFLIGHT.iterdir() if p.is_file())]
    t.receipt(files,PREFLIGHT/'LOCAL_READBACK.json')
    print('T1000 PREFLIGHT',result,flush=True)


def register():
    isolation()
    assert not AUTH.exists() and not OUT.exists()
    assert fixed.sha(source.AUTH)==os.environ['T998_SHA']== 'a2ed4a84061ca0fe56b67fb605a7d51f8918ef4212df28cac0ef0acc552fef94'
    assert fixed.sha(src.AUTH)==src.EXPECTED== '3cb72e9f0e1b5e700677615699eb496a8348a3bb7c18b49829f5f70975aabfba'
    assert fixed.sha(JOINT)=='5c29819b5dcdc41e3e21e713e975c2e2efa9655f628852e2a0e5b821e383932b'
    assert fixed.sha(FAILURE)=='0c4fa1840dab7724d155be7e0a211b35e67d370c971d6f8398d57f332f422da2'
    archived.retired(source.OUT,source.AUTH)
    old = read(archived.AUTH)
    assert fixed.base.service.startticks(old['service_pid'])!=old['service_ticks']
    audit = read(source.OUT/'audit/RESULT.json')
    assert audit['state']=='AUDIT_PASS' and not audit['passed'] and audit['sha']==fixed.sha(FORECAST)
    inputs = read(source.AUTH)['inputs'].copy()
    receipts = [JOINT,FAILURE,source.OUT/'LOCAL_READBACK.json',PREFLIGHT/'LOCAL_READBACK.json']
    for file in receipts:
        t.check_receipt(file)
        for entry in read(file)['members']:
            prior = inputs.setdefault(entry['path'],entry['sha256'])
            assert prior==entry['sha256']
    for file in [*receipts,*FILES,source.AUTH,FORECAST,archived.AUTH]:
        inputs[base.pin(file)] = fixed.sha(file)
    s.leases.verify_inputs(dict(inputs=inputs))
    pre = read(PREFLIGHT/'RESULT.json')
    assert pre['known_cancellation']==96 and pre['archived_failure_reproduced']==2
    assert pre['rejected']==['shape','nonfinite','index']
    charged = (src.OUT,src.REPORT,source.OUT,R/'t997_evidence',archived.OUT,FAILURE.parent,PREFLIGHT)
    byte_count = sum(f.stat().st_size for folder in charged for f in folder.rglob('*') if f.is_file())
    assert byte_count+12*2**20<2**30
    pid = int(os.environ['STAGE_SERVICE_PID'])
    spec = dict(inputs=inputs,service_pid=pid,service_ticks=fixed.base.service.startticks(pid),
                source_bytes=byte_count,bytes_max=12*2**20,cpu=14,prefixes_per_path=384,
                risk_outputs_per_path=768,physical=0,actor_updates=0,optimizer_steps=0)
    assert spec['service_ticks']
    write(AUTH,spec)
    OUT.mkdir()
    print('T1000 REGISTERED',fixed.sha(AUTH),len(inputs),flush=True)


def center_status(cold):
    score = read(src.OUT/'score/RESULT.json')['rows'][:192]
    safe = []
    for i,r in enumerate(score):
        guard()
        assert r['key']==f'L{i:02d}' and r['arm']=='center'
        if cold:
            _,b,g=src.plan.load(fixed.ROOT/r['source'])
            value=bool(b[-1,4] and not b[-1,3] and not b[-1,6] and g[:,20:23].min()>=.05)
            assert value==r['clear']
        else:
            value=r['clear']
        safe.append(value)
    assert sum(safe)==81
    return safe


def run(role):
    if role=='preflight':
        return preflight()
    if role=='prepare':
        return register()
    guard()
    spec=read(AUTH)
    assert spec['service_pid']==int(os.environ['STAGE_SERVICE_PID'])
    assert fixed.base.service.startticks(spec['service_pid'])==spec['service_ticks']
    s.leases.verify_inputs(spec)
    assert not (OUT/'STOP').exists() and not list(OUT.rglob('FAIL*'))
    s.pilot.OUT,s.pilot.AUTH=OUT,AUTH
    if role=='close':
        audit=s.end('audit')
        assert audit['state']=='AUDIT_PASS' and fixed.sha(OUT/'estimate/RESULT.json')==audit['sha']
        assert audit['maximum']<=1.e-10
        files=[AUTH,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<spec['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('T1000 READBACK',len(files),audit['maximum'],flush=True)
        return

    def compute_role():
        cold=role=='audit'
        rows=source.dataset(cold)
        result=check.compute(FORECAST,rows,center_status(cold),cold,guard)
        assert result['prefixes']==384 and result['predictions']==768
        if not cold:
            return result
        a=s.end('estimate')
        error=check.compare(a,result)
        return dict(state='AUDIT_PASS',sha=fixed.sha(OUT/'estimate/RESULT.json'),
                    maximum=error,summary=result['summary'],cases=result['cases'],
                    offset_supported=result['offset_supported'],prefixes=result['prefixes'],
                    predictions=result['predictions'],physical=0,fit=0,actor_updates=0,missing=0)

    s.l.record(OUT/role,compute_role)
    print('T1000',role,'complete',flush=True)


if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1]
        assert role in ('preflight','prepare','estimate','audit','close')
        assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
        try:
            run(role)
        except BaseException:
            if OUT.is_dir() and not (OUT/'LOCAL_READBACK.json').exists():
                write(OUT/f'FAILURE_{role}.json',dict(error=traceback.format_exc()))
            raise

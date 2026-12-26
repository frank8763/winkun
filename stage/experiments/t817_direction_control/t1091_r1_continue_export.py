"""Recover the COMPLETED first episode by reading it. Dispatch only unused slots of the original registration."""
import json
import os
from pathlib import Path
import sys
import time
import traceback
import t1091_r1_native_export as n
import t1091_r1_cold as c
import t1091_r1_exporter as x

O=x.OUT
FIRST=n.LIVE/'T1091-R1-smoke-01-b0'
FOLDER=O/'remaining'
REC=O/'CONTINUATION.json'


def inputs():
    reg=x.read(n.AUTH)
    assert x.sha(n.AUTH)=='5634609dca1f6b0dd91103914173fc596d77d4fcdfb7101b9b6af2992c9368cc'
    assert reg['cards']==x.design() and x.sha(O/'zero_bound/RESULT.json')==reg['zero_sha']
    current=n.source_pins()
    diff={k for k in current if current[k]!=reg['sources'][k]}
    assert {Path(k).name for k in diff}=={f't1091_r1_{v}.py' for v in ('exporter','cold','synthetic_export')}
    for k in diff:
        assert x.sha(O/'initial_sources'/Path(k).name)==reg['sources'][k]
    assert list(n.LIVE.glob('T1091*'))==[FIRST] and (n.LIVE/'steps.u8').read_bytes()==b'1'*900
    assert x.read(FIRST/'DONE.json')['steps']==900 and x.read(FIRST/'DONE.json')['status']=='timeout'
    pid=x.read(n.LIVE/'START.json')
    path=Path(f"/proc/{pid['pid']}/stat")
    assert not path.exists() or int(path.read_text().rsplit(')',1)[1].split()[19])!=pid['ticks']
    for path in [Path(__file__).resolve(),n.AUTH,*n.LIVE.rglob('*'),*list((O/'synthetic_corrected').rglob('*')),
                 *O.glob('*failure*json'),*(O/'initial_sources').glob('*')]:
        if path.is_file():
            current[str(path.relative_to(x.ROOT))]=x.sha(path)
    return current


def recover():
    load=lambda k:[json.loads(s) for s in (FIRST/(k+'.jsonl')).read_text().splitlines()]
    pre,frames,ticks=map(load,['pre','frames','ticks'])
    assert len(ticks)==900 and len(pre)==4
    limits=x.read(FIRST/'limits.json')
    for t in ticks:
        center,_,ctrl,_=c.action(t['entered'],limits)
        c.same(center,t['center'])
        c.same(ctrl,t['ctrl'])
    rows=[]
    for p in pre:
        r=x.finish(p,ticks[p['physics_step_index']:],limits)
        c.validate(r,p,frames,ticks,limits,c.check_units(x.unit_map()),x.sha(n.LIVE/'FIELD_UNIT_MAP.json'))
        rows.append(r)
    return rows


def main(mode):
    guard=x.Guard()
    assert not FOLDER.exists() and not (O/'export').exists()
    if mode=='check':
        assert not REC.exists()
        import t1091_r1_synthetic_export as test
        test.run(O/'synthetic_corrected')
        rows=recover()
        x.write(REC,dict(parent_sha=x.sha(n.AUTH),sources=inputs(),
            reason='Initial readout omitted final Stage17 E1E rear half-gap factor 2. Source module lines 421-450. No change to physics, controls, rows, gates, seed or layout.',
            recovered_hashes=[r['row_hash'] for r in rows],recovered_steps=900,
            remaining=[(f,b) for f in x.design() for b in range(4) if f+'-b'+str(b)!=FIRST.name],
            remaining_max_steps=9900,remaining_wall_s=180,resources=guard.stats(),**x.BASE))
        print('CORRECTED SYNTHETIC AND FIRST 900 STEPS VERIFIED')
        return
    assert mode=='remaining'
    spec=x.read(REC)
    assert inputs()==spec['sources'] and len(spec['remaining'])==11
    rows=recover()
    assert spec['recovered_hashes']==[r['row_hash'] for r in rows]
    FOLDER.mkdir()
    x.write(FOLDER/'START.json',dict(**x.identity(),auth=x.sha(REC)))
    unitsha=x.sha(n.LIVE/'FIELD_UNIT_MAP.json')
    resets=x.read(O/'zero_bound/RESULT.json')['reset']
    with n.native(FOLDER,guard,False) as engine,(FOLDER/'steps.u8').open('xb',buffering=0) as ledger:
        for family,b in spec['remaining']:
            assert time.monotonic()-guard.start<170 and ledger.tell()<=9000
            ep=FOLDER/(family+f'-b{b}')
            assert not (n.LIVE/ep.name).exists()
            rows.extend(n.capture(engine,ep,family,b,guard,ledger,unitsha,resets[family]))
        total=ledger.tell()+900
    assert total<=10800
    x.write(FOLDER/'RESULT.json',dict(steps=total-900,total_steps=total,resources=guard.stats(),**x.BASE))
    out=O/'export'
    out.mkdir()
    x.write(out/'FIELD_UNIT_MAP.json',x.unit_map())
    assert x.sha(out/'FIELD_UNIT_MAP.json')==unitsha
    x.bundle(out,rows)
    assert sum(p.stat().st_size for p in O.rglob('*') if p.is_file())<x.LIMIT
    x.write(out/'RESULT.json',dict(status='CAPTURED_PENDING_AUDIT',steps=total,rows=len(rows),**x.BASE))
    print('TOTAL',total,len(rows))


if __name__=='__main__':
    with x.locked():
        try:
            main(sys.argv[1])
        except BaseException:
            x.write(O/('continuation_failure_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

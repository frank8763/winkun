"""Offline risk-set description, readback and later verification. Never issue a native command."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from t1091_r1_exporter import locked, Guard

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
O=ROOT/'stage/runs/t817_direction_control/t1091_r1_export_smoke_v1'
F=O/'export'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lines=lambda p:[json.loads(s) for s in p.read_text().splitlines()]


def put(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,allow_nan=False,indent=2,sort_keys=True,ensure_ascii=False)
        f.write('\n')


def riskset():
    rec=read(O/'audit/RESULT.json')
    assert rec['status']=='PASS_MEASUREMENT_AUDIT_ONLY'
    rows=lines(F/'manifest.jsonl')
    groups=collections.defaultdict(list)
    for row in rows:
        groups[row['episode_id']].append(row)
    items=[]
    for episode,data in groups.items():
        path,=[p/episode for p in (O/'native',O/'remaining') if (p/episode).exists()]
        ticks=lines(path/'ticks.jsonl')
        for r in data:
            step=r['physics_step_index']
            t=ticks[step-1]
            assert t['time']==r['decision_time_s']
            hist=[v['step'] for v in ticks[:step] if min(v['gap'])<.05]
            future=[v for v in ticks[step:step+300] if min(v['gap'])<.05 or v['flags'][0]]
            lead=(ticks[-1]['time']-r['decision_time_s']) if r['collision'] else None
            items.append(dict(row_hash=r['row_hash'],episode=episode,step=step,
                     group=[r['layout_family_id'],r['decision_index'],r['observation_hash']],
                     cutoff_gap_m=t['gap'],already_below_50mm=min(t['gap'])<.05,
                     prior_breach_step=min(hist) if hist else None,
                     first_future_low_or_collision_step=future[0]['step'] if future else None,
                     collision_lead_s=lead,complete=r['window_complete'],positive=r['collision']))
    pos=[r for r in items if r['positive']]
    result=dict(type='POST_HOC_AUDIT_ONLY_DO_NOT_FEED_TO_MODEL',
                rows=len(items),positive=len(pos),below_at_cutoff=sum(r['already_below_50mm'] for r in pos),
                no_prior_breach=sum(r['prior_breach_step'] is None for r in pos),
                already_below_lead_s=[r['collision_lead_s'] for r in pos if r['already_below_50mm']],
                unique_positive_episodes=len({r['episode'] for r in pos}),records=items)
    put(O/'audit/RISK_SET.json',result)
    print({k:v for k,v in result.items() if k!='records'})


def seal(guard):
    reg=read(O/'REGISTRATION.json')
    audit=read(O/'audit/RESULT.json')
    support=read(O/'audit/SUPPORT_GEOMETRY.json')
    risk=read(O/'audit/RISK_SET.json')
    synth=read(O/'synthetic_corrected/RESULT.json')
    assert audit['total_steps']==10022 and audit['counts']==read(F/'manifest_counts.json')
    assert synth['production_plant_cases']==5 and len(synth['negative_tests'])==19
    assert risk['below_at_cutoff']==4 and risk['no_prior_breach']==8 and support['outside']==10
    assert read(O/'remaining/RESULT.json')['total_steps']==audit['total_steps']
    for p in [O/'SUMMARY.md']:
        for href in re.findall(r'\]\((.*?)\)',p.read_text()):
            assert (p.parent/href).resolve().is_file(),href
    result=dict(state='EXPORT_SMOKE_AUDITED',overall_training_gate='NO-GO',training_authorized=False,
                time='PASS_NEW_ROWS_ONLY',units='PASS_120_SOURCE_AND_RECONSTRUCTION',censoring='PASS_PILOT',
                action_mapping='PASS_PER_TICK',action_distance='COMPUTABLE_PILOT_ONLY',
                actor_support='NOT_TESTED',new_physics=audit['total_steps'],actor_updates=0,optimizer_steps=0,
                risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',
                initial_producer='FAILED_FIRST_EPISODE_SUMMARY',recovered_first_steps=900,
                new_remaining_steps=9122,duplicate_episodes=0,source_sha=sha(O/'CONTINUATION.json'),
                counts=audit['counts'],independent_checks=audit['independent_checks'],support=audit['support'],
                post_hoc_outside_convex_hull=support['outside'],remote='NOT_VERIFIED')
    put(O/'RESULT.json',result)
    files={p for p in O.rglob('*') if p.is_file()}
    files.update(ROOT/k for k in reg['sources'])
    files.update(ROOT/k for k in read(O/'CONTINUATION.json')['sources'])
    files.update(HERE/f't1091_r1_{name}' for name in ('export_close.py','support_geometry.py','export_audit.py','remaining.sh'))
    files.update([HERE/'t946_geometry.py',ROOT/'stage/experiments/night_20261130_1201/stage1130_resources.py'])
    manifest=O/'SOURCE_AND_OUTPUT_SHA256.txt'
    with manifest.open('x') as out:
        for path in sorted(files):
            guard.check()
            out.write(sha(path)+'  '+str(path.relative_to(ROOT))+'\n')
    assert verify(guard)==len(files)
    charged=sum(p.stat().st_size for p in O.rglob('*') if p.is_file())
    assert charged+65536<reg['max_bytes']
    put(O/'LOCAL_READBACK.json',dict(state='LOCAL_SHA256_READBACK_PASS',files=len(files),list_sha256=sha(manifest),
        bytes_before_receipt=charged,budget_bytes=reg['max_bytes'],final_check=guard.stats(),remote='NOT_VERIFIED',
        timestamp_ns=time.time_ns(),training=False,actor_updates=0,optimizer_steps=0,physics_steps_added_by_readback=0))


def verify(guard):
    manifest=O/'SOURCE_AND_OUTPUT_SHA256.txt'
    receipt=O/'LOCAL_READBACK.json'
    if receipt.exists():
        assert sha(manifest)==read(receipt)['list_sha256']
    entries=manifest.read_text().splitlines()
    seen=set()
    for line in entries:
        guard.check()
        h,p=line.split('  ',1)
        assert p not in seen and (ROOT/p).resolve().is_relative_to(ROOT)
        assert sha(ROOT/p)==h,p
        seen.add(p)
    if receipt.exists():
        assert len(seen)==read(receipt)['files']
    print('PASS',len(seen),sha(manifest))
    return len(seen)


if __name__=='__main__':
    with locked():
        guard=Guard()
        if sys.argv[1]=='riskset':
            riskset()
        elif sys.argv[1]=='seal':
            seal(guard)
        else:
            assert sys.argv[1]=='verify'
            verify(guard)

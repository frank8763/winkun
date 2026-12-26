"""Reconcile events for T988 by direct child identity and physical core."""
import json
from t988_readback import OUT,read,fixed

def verify(role):
    d=OUT/role
    stats=read(d/'SAMPLING.json')
    assert fixed.sha(d/'ISOLATION.jsonl')==stats['ledger_sha256']
    rows=[json.loads(v) for v in (d/'ISOLATION.jsonl').read_text().splitlines()]
    children={};stops={};events=[];warnings=[];busy=set()
    moves=0;manager=14;affinity=set()
    for r in rows:
        kind=r['event']
        if kind=='monitor_move':
            assert manager==r['previous'] and r['cpu'] in [*range(8,16),*range(24,32)]
            assert r['cpu']%16 not in busy
            moves+=1;manager=r['cpu']
            affinity.add(manager)
        if kind=='spawn':
            v=read(d/f"slot{r['slot']}"/'START.json')
            assert (r['pid'],r['ticks'],r['cpu'])==(v['pid'],v['ticks'],v['cpu'])
            assert r['core']==r['cpu']%16 and r['pid'] not in children
            children[r['pid']]=(r['ticks'],r['cpu'])
        if kind=='overlap':
            busy=set(r['affected_cores'])
            assert busy and all(8<=x<=15 for x in busy)
            warnings.append(dict(ns=r['ns'],wall_ns=r['wall_ns'],cores=sorted(busy),owners=sorted(set(o['group'] for o in r['owners']))))
        if kind=='clear':
            busy=set()
        if kind not in ('stop_sent','stop_observed','continue_sent'):continue
        pid=r['pid']
        assert children[pid]==(r['ticks'],r['cpu'])
        if kind=='stop_sent':
            assert pid not in stops
            stops[pid]=dict(pid=pid,ticks=r['ticks'],cpu=r['cpu'],start=r['stop_ns'])
        if kind=='stop_observed':
            assert stops[pid]['start']==r['stop_ns'] and 'observed' not in stops[pid]
            stops[pid]['observed']=r['ns']
        if kind=='continue_sent':
            e=stops.pop(pid)
            assert e['start']==r['stop_ns']<=e['observed']<=r['continue_ns']
            assert r['core'] not in busy and r['elapsed_ns']==r['continue_ns']-r['stop_ns']
            events.append(dict(**e,continued=r['continue_ns'],seconds=r['elapsed_ns']/1e9))
    assert manager==14
    assert not stops and not busy and len(children)==16
    assert len(events)==stats['pauses']==stats['resumes']
    return dict(monitor_moves=moves,manager_cpus=sorted(affinity),samples=stats['samples'],overlap_samples=stats['overlap_samples'],workers=len(children),events=events,
                observed_changes=warnings,worker_seconds=sum(e['seconds'] for e in events))

def summary():
    return {role:verify(role) for role in ('center','measure')}

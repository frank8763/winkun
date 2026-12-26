"""Account for already retired workers with completed records at a stop request."""
from t990_confirm import _read,_sha,_retired,CPUS
import json
def ledger(work, stats):
    assert _read(work/'SAMPLING.json') == stats
    source = work/'ISOLATION.jsonl'
    assert _sha(source) == stats['ledger_sha256'] and stats['cpus'] == CPUS
    rows = list(map(json.loads, source.read_text().splitlines()))
    assert rows[0]['event'] == 'monitor' and rows[-1]['event'] == 'complete'
    assert [r['ns'] for r in rows] == sorted(r['ns'] for r in rows)
    children, exits, stopped, pauses, overlap = {}, set(), {}, [], []
    terminal = []
    manager = 14
    busy = set()
    for r in rows:
        kind = r['event']
        if kind == 'monitor':
            v = _read(work/'START.json')
            assert all(r[k] == v[k] for k in ('pid', 'ticks', 'cpu'))
        elif kind == 'monitor_move':
            assert manager == r['previous']
            manager = r['cpu']
            assert manager in CPUS and manager % 16 not in busy
        elif kind == 'overlap':
            busy = set(r['affected_cores'])
            assert busy and busy <= set(range(8, 16))
            assert {j % 16 for owner in r['owners'] for j in owner['cpus']} == busy
            overlap.append(dict(cores=sorted(busy), ns=r['ns'],
                                groups=sorted({x['group'] for x in r['owners']})))
        elif kind == 'clear':
            busy.clear()
        elif kind in ('spawn', 'exit', 'stop_sent', 'stop_observed', 'continue_sent', 'exit_during_stop'):
            slot = r['slot']
            ident = (r['pid'], r['ticks'], r['cpu'])
            assert CPUS[slot] == r['cpu'] and r['core'] == r['cpu'] % 16
            if kind == 'spawn':
                v = _read(work/f'slot{slot}'/'START.json')
                assert ident == (v['pid'], v['ticks'], v['cpu']) and slot not in children
                children[slot] = ident
                continue
            assert children[slot] == ident and slot not in exits
            if kind == 'exit':
                assert r['code'] == 0 and slot not in stopped
                exits.add(slot)
            elif kind == 'stop_sent':
                assert slot not in stopped
                stopped[slot] = [r['stop_ns']]
            elif kind == 'exit_during_stop':
                assert work.name in ('prefix','prefixqr')
                assert stopped.pop(slot)==[r['stop_ns']]
                request,=[x for x in rows if x['event']=='stop_sent' and x['slot']==slot and x['stop_ns']==r['stop_ns']]
                directory=work/f'slot{slot}'
                assert _read(directory/'END.json')['state']=='PASS'
                end=(directory/'END.json').stat().st_mtime_ns
                assert (directory/'RESULT.json').stat().st_mtime_ns<=end<request['wall_ns']<r['wall_ns']
                assert _retired(r['pid'],r['ticks'])
                terminal.append(dict(slot=slot,cpu=r['cpu'],pid=r['pid'],ticks=r['ticks'],
                    completion_before_request_ms=(request['wall_ns']-end)/1e6))
            elif kind == 'stop_observed':
                assert stopped[slot] == [r['stop_ns']]
                stopped[slot].append(r['ns'])
            else:
                start, observed = stopped.pop(slot)
                assert start == r['stop_ns'] <= observed <= r['continue_ns']
                assert r['core'] not in busy and r['elapsed_ns'] == r['continue_ns'] - start
                pauses.append(dict(cpu=r['cpu'], seconds=r['elapsed_ns']/1e9))
        else:
            assert kind in ('batch', 'complete'), kind
    assert not busy and not stopped and manager == 14
    assert set(children) == exits == set(range(16))
    assert len(pauses)==stats['resumes'] and len(pauses)+len(terminal)==stats['pauses']
    assert len({r['slot'] for r in terminal})==len(terminal)
    assert rows[-1]['samples'] == stats['samples'] and rows[-1]['overlap_samples'] == stats['overlap_samples']
    return dict(exit_during_stop=terminal,requests=stats['pauses'],workers=len(exits), samples=stats['samples'], overlap_samples=stats['overlap_samples'],
                waves=stats['waves'], pauses=pauses, overlap=overlap, ledger_sha256=_sha(source))





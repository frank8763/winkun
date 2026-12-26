"""Independent four-condition timing verification for T1024, with no simulator imports.

Read the sealed trajectory streams. Reuse the single-episode, ledger, process and
digest verifiers from T990. Reconstruct all four one-factor comparisons per family
independently of their order in the trial output.
"""
from pathlib import Path

import numpy as np

from t990_confirm import (ARMS, CPUS, ROOT, _counts, _episode, _ledger, _read,
                          _receipt, _retired, _sha)


LAYOUTS = ('FS', 'FF', 'NS', 'NF')
EDGES = ((0, 2), (1, 3), (0, 1), (2, 3))


def _examine(family, cards, proof, refs, signs):
    keys = [f'L{4*family+u:02d}' for u in range(4)]
    anchor = cards[keys[0]]
    for m, key in enumerate(keys):
        c = cards[key]
        assert c['layout'] == LAYOUTS[m] and c['family'] == family
        assert all(c[k] == anchor[k] for k in ('pose','goal','radii'))
        assert c['org'][2]==anchor['org'][2]
        assert c['org'][0][0]==anchor['org'][0][0] and c['org'][1][0]==anchor['org'][1][0]
        if refs[key]['pedestrians'] is not None:
            for target in (0,1):
                x,y=c['org'][target]
                dx,dy=refs[key]['pedestrians'][target*2:target*2+2]
                np.testing.assert_allclose([dx,dy],[x,y+(.219 if y<c['pose'][1] else -.219)],rtol=0.,atol=1e-12)
    edges = []
    for edge, (a, b) in enumerate(EDGES):
        left, right = keys[a], keys[b]
        factor = family % 2
        lp, rp = cards[left]['paths'], cards[right]['paths']
        lc,rc=cards[left],cards[right]
        assert lp[1-factor]==rp[1-factor] and lp[2]==rp[2]
        assert lc['org'][1-factor]==rc['org'][1-factor]
        assert lc['crossings'][1-factor]==rc['crossings'][1-factor]
        diff=abs(lc['org'][factor][1]-lc['pose'][1])-abs(rc['org'][factor][1]-rc['pose'][1])
        lv,rv=[abs(path[factor][-1][2]) for path in (lp,rp)]
        if edge<2:
            assert lp==rp and abs(diff-[.05,.07][factor])<1.e-12
            assert abs((lc['crossings'][factor]-rc['crossings'][factor])*lv-diff)<1.e-12
        else:
            assert lc['org']==rc['org'] and abs(rv-lv-[.04,.046][factor])<1.e-12
            assert [.198,.232][factor]<=(lv+rv)*.5<=[.222,.258][factor]
        assert cards[keys[1]]['crossings'][factor]<cards[keys[2]]['crossings'][factor]
        for key in (left, right):
            c = cards[key]
            first, second = c['paths'][factor]
            assert first[0] == .5 and second[0] == 12.
            assert abs(abs((first[2]+second[2])/2)-.219) < 1.e-12
            distance = c['pose'][1] - c['org'][factor][1]
            crossing = .5 + (distance - first[2]*.5)/second[2]
            assert 1. < crossing <= 12.
            assert abs(crossing - c['crossings'][factor]) < 1.e-12
        assert cards[left]['crossings'][factor] > cards[right]['crossings'][factor]
        p, q = signs[left], signs[right]
        active = bool(p and q)
        v = dict(family=family, factor_index=edge, edge=4*family+edge, edge_id=4*family+edge, keys=[left, right],
                 factor=('front', 'rear')[factor], signs=[p, q], both_active=active,
                 reverse=active and p != q, same=active and p == q,
                 near=False, history_different=False)
        if p is not None and q is not None:
            x, y = (refs[k]['obs'].astype(np.float64) for k in (left, right))
            laser = abs(x[:, :48] - y[:, :48])
            now, past = float(laser[5].mean()), float(laser[1:5].max())
            v.update(near=now <= .01, history_different=past >= .001, current_mae=now, history_max=past,
                     current_scan_mean_m=6*now, current_scan_max_m=6*float(laser[5].max()),
                     history_max_m=6*past, current_body_max=float(abs(x[5, 48:57]-y[5, 48:57]).max()))
        edges.append(v)
    return edges


def verify(out, auth, guard, service=None):
    """Reconstruct the completed trial without file writes or simulator access."""
    assert __debug__
    guard()
    out, auth = Path(out).resolve(), Path(auth).resolve()
    assert out.is_relative_to(ROOT) and auth.is_relative_to(ROOT)
    assert not (out/'STOP').exists() and not list(out.rglob('FAIL*'))
    if service is not None:
        assert _retired(*service)
    manifest = _receipt(out, auth, guard)
    pin = _sha(auth)
    spec = _read(auth)
    cards = spec['cards']
    assert set(cards) == {f'L{j:02d}' for j in range(192)}
    starts = sorted(out.rglob('START.json'))
    for p in starts:
        v = _read(p)
        assert _retired(v['pid'], v['ticks']) and v['auth'] == pin and v['cpu'] in CPUS
        assert _read(p.parent/'END.json')['state'] == 'PASS'
    assert len(starts) == 40
    a = _read(out/'audit/RESULT.json')
    score = _read(out/'score/RESULT.json')
    assert a['state'] == 'AUDIT_PASS' and not a['actor_updates'] and not a['missing']
    assert _sha(out/'score/RESULT.json') == a['score_sha'] and a['analysis'] == score['analysis']
    resources = {role:_ledger(out/role, a['resources'][role]) for role in ('center', 'measure')}
    proof = _read(out/'verify/RESULT.json')
    assert proof == _read(out/'zero/RESULT.json')
    raw = {(r['key'], r['arm']):r for r in score['rows']}
    assert len(raw) == len(score['rows']) == len(list(out.rglob('steps.u8')))
    assert {r['key']:r['side'] for r in score['analysis']['table']} == {k:v['layout'] for k,v in cards.items()}
    entries, refs, signs = {}, {}, {}
    for i in range(192):
        key = f'L{i:02d}'
        card = cards[key]
        wanted=['851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9','379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1'][(i//8)%2]
        assert wanted==card['policy_sha']==spec['per_start_policy'][i]
        shift=.04*((i//16)%2)
        assert card['long_shift']==shift
        x=card['pose'][0]
        assert 1.085-1e-12<=card['org'][0][0]-x-shift<=1.125+1e-12
        assert .456-1e-12<=x+shift-card['org'][1][0]<=.486+1e-12
        for arm in ARMS:
            if (key,arm) in raw:
                assert _read(ROOT/raw[key,arm]['source']/'DONE.json')['cal']['sha']==wanted
        guard()
        entries[key, 'center'], refs[key] = _episode(out, raw[key, 'center'], card, proof[key], None)
        if len(refs[key]['actions']) < 6:
            assert not any((key, arm) in raw for arm in ARMS[1:])
            signs[key] = None
            continue
        for arm in ARMS[1:]:
            guard()
            entries[key, arm], _ = _episode(out, raw[key, arm], card, proof[key], refs[key])
        lo, hi = entries[key, 'drive_a'], entries[key, 'drive_b']
        assert lo['prefix'] == hi['prefix']
        delta = lo['cost'] - hi['cost']
        signs[key] = (int(delta >= .01)-int(delta <= -.01)) if lo['prefix'] >= .05 else 0
    assert set(raw) == set(entries)
    by_arm = {arm:_counts([v for (_, name), v in entries.items() if name == arm]) for arm in ARMS}
    totals = _counts(list(entries.values()))
    assert totals == a['totals'] and totals['steps'] == a['physics'] <= spec['maximum']
    assert totals['decisions'] == a['decisions']
    details = [r for j in range(48) for r in _examine(j, cards, proof, refs, signs)]
    assert [r['edge_id'] for r in details] == list(range(192))
    reverse_ids = [r['edge_id'] for r in details if r['reverse']]
    same_ids = [r['edge_id'] for r in details if r['same']]
    assert len(reverse_ids)+len(same_ids) == sum(r['both_active'] for r in details)
    informative = [r['edge_id'] for r in details if r['reverse'] and r['near'] and r['history_different']]
    support = a['analysis']['support']
    assert support['signs'] == [signs[f'L{i:02d}'] or 0 for i in range(192)]
    assert support['same'] == same_ids and support['reverse'] == reverse_ids and support['informative'] == informative
    assert support['both'] == sorted(same_ids+reverse_ids)
    assert a['analysis']['by_arm'] == by_arm
    valid = sum(entries[k, 'drive_a']['prefix'] >= .05 for k in signs if signs[k] is not None)
    assert valid == support['valid']
    qualifying = dict(reverse=reverse_ids, same=same_ids)
    groups = {key: sorted({int(i)//4 for i in ids}) for key, ids in qualifying.items()}
    gate = dict(coverage=valid == 192, **{k:len(v) >= 8 for k,v in groups.items()})
    assert gate == support['gate'] and all(gate.values()) == support['passed']
    assert support['eligible'] == (all(gate.values()) and totals['boundary'] == 0)
    guard()
    return dict(state='COLD_RECOUNT_PASS', auth=pin, receipt=manifest, resources=resources, totals=totals,
                by_arm=by_arm, processes=len(starts), service_exited=True if service is not None else None,
                families=details, family_count=48, both_active=sum(r['both_active'] for r in details),
                reverse=len(reverse_ids), reverse_ids=reverse_ids, same=len(same_ids), same_ids=same_ids,
                informative_ids=informative, qualifying_families=groups, valid=valid, gate=gate,
                near=sum(v['near'] for v in details),
                history_different=sum(v['history_different'] for v in details),
                reverse_near_history=sum(v['near'] and v['history_different'] and v['reverse'] for v in details),
                observed=sum(v is not None for v in signs.values()), active=sum(bool(v) for v in signs.values()),
                safety_flips=sum(entries[k, 'drive_a']['clear'] != entries[k, 'drive_b']['clear']
                                 for k in signs if signs[k] is not None),
                actor_updates=0, physics_added=0, remote_readback=False)


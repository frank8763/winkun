"""Close the archived G evaluation using its existing scalar recount and frozen outputs."""
import os
from collections import Counter

import t1025_trial as run
from t990_confirm import _ledger

ROOT = run.fixed.ROOT
E, D, R = run.E, run.D, run.R
DEV = R / 't1023_joint'
PHYS = R / 't1024_timing'
TEST = R / 't1025_transfer'
DEST = R / 't1025_evidence'
CHECK = DEST / 'CHECK.json'
DOC = D / 'T1025_JOINT_RESULTS.md'
PAPER = D / 'T1025_PAPER_NOTE.md'
FIG = D / 'T1025_TRANSFER.png'
RECEIPT = DEST / 'LOCAL_READBACK.json'
read, sha = run.read, run.fixed.sha
LABELS = {'split': '原分人', 'mlp': '强直接', 'joint': '联合残差', 'independent': '拆开动作'}
ARMS = {'center': '原控制', 'drive_a': '减小驱动', 'drive_b': '增大驱动'}
GROUPS = {'all': '全部', 'original': '原控制器', 'alternate': '替代控制器',
          'standard': '常规交会', 'shift': '交会前移', 'cell00': '原控常规',
          'cell01': '原控前移', 'cell10': '替代常规', 'cell11': '替代前移'}
MODES = {'clean': '原始', 'noise': '扰动'}
RECEIPTS = {
    DEV: '4db861492241ca1a5bd210cd702c0c17da23661915553e7b7513ea938152b4e6',
    PHYS: '5756a144267b4e7e92fecd8b9734f3908133582c425429c9ae5878a081fc8c60',
    run.REPORT: 'f32572151215c028de1b984a57a236e84627773a8b82ba8ef94ff707a0a27635',
    TEST: '3f5556240f08da050fdb2e94107d95c0e3ab4ac4fe9b95b9fc3c3ec67b7162d3',
}


def verify_records():
    run.guard()
    assert os.sched_getaffinity(0) == {14}
    assert sha(CHECK) == '9a54a4e00a052dff9191047355587021976841df228037a1a82c2054ecfaae9c'
    assert read(run.SEAL)['inputs'] == run.pin_files()
    assert sha(run.SEAL) == read(run.AUTH)['code_lock']
    assert sha(run.AUTH) == 'fd64be416eb1703ee1941fa5030c897fa96b944d7f18ea66cf95a7222d85e836'
    assert sha(run.src.AUTH) == run.PIN
    assert sha(E / 't1025_report.py') == read(DEST / 'REPORT_FAILURE.json')['original_report_sha']
    entries = {}
    for auth in (D / 'T1023_JOINT_AUTHORIZATION.json', run.src.AUTH, run.AUTH):
        spec = read(auth)
        assert run.fixed.base.service.startticks(spec['service_pid']) != spec['service_ticks']
        assert spec['optimizer_steps'] == 0
        for path, digest in spec['inputs'].items():
            assert entries.setdefault(path, digest) == digest
    for index, (path, digest) in enumerate(entries.items()):
        if index % 64 == 0:
            run.guard()
        assert sha(ROOT / path) == digest, path
    receipt_counts = {}
    for directory, digest in RECEIPTS.items():
        run.guard()
        receipt = directory / 'LOCAL_READBACK.json'
        assert sha(receipt) == digest
        run.t.check_receipt(receipt)
        receipt_counts[directory.name] = len(read(receipt)['members'])
    ledger = []
    seen = set()
    for directory, auth, count in [(PHYS, run.src.AUTH, 40), (TEST, run.AUTH, 38)]:
        starts = list(directory.rglob('START.json'))
        assert len(starts) == count and not list(directory.glob('FAIL*')) and not (directory / 'STOP').exists()
        digest = sha(auth)
        for path in starts:
            record = read(path)
            assert record['auth'] == digest and record['cpu'] in run.CPUS
            assert run.fixed.base.service.startticks(record['pid']) != record['ticks']
            assert read(path.with_name('END.json'))['state'] == 'PASS'
            seen.add((record['pid'], record['ticks']))
        audit = read(directory / 'audit/RESULT.json')
        assert audit['state'] == 'AUDIT_PASS' and audit['actor_updates'] == audit['missing'] == 0
        for role, meta in audit['resources'].items():
            checked = _ledger(directory / role, meta)
            assert checked['workers'] == 16 and meta['pauses'] == meta['resumes']
            ledger.append(meta)
    assert len(seen) == 78
    dev = read(DEV / 'AUDIT.json')
    phys = read(run.REPORT / 'DETAIL.json')
    audit = read(TEST / 'audit/RESULT.json')
    checked = read(CHECK)
    assert dev['state'] == 'AUDIT_PASS' and dev['weights'] == sha(run.JOINT) == run.JOINT_SHA
    assert dev['actor_updates'] == dev['physics'] == 0
    assert phys['state'] == 'COLD_RECOUNT_PASS' and phys['eligible'] and checked['physical'] == phys
    assert audit['sha'] == sha(TEST / 'estimate/RESULT.json')
    assert audit['optimizer_steps'] == audit['solves_per_path'] == audit['physics'] == 0
    assert checked['state'] == 'INDEPENDENT_RECOUNT_PASS' and checked['development']['checked']
    assert checked['gates'] == audit['summary']['gate'] == read(TEST / 'estimate/RESULT.json')['gate']
    assert {name for name, ok in checked['gates'].items() if ok} == {'complete', 'transfer'}
    resource = {k: sum(item[k] for item in ledger) for k in ['pauses', 'resumes', 'overlap_samples', 'samples']}
    resource['waves'] = [item['waves'] for item in ledger]
    resource['gpu'] = [entry['gpu']['enabled'] for entry in (dev, phys, audit)]
    return dict(inputs=len(entries), receipt_members=receipt_counts, retired_records=len(seen),
                retired_services=3, resources=resource, local_readback=True, remote_readback=False)


def describe_safety(checked, audit):
    rows = read(PHYS / 'score/RESULT.json')['rows']
    records = {(int(row['key'][1:]), row['arm']): row for row in rows}
    assert len(rows) == len(records) == 576
    cards = read(run.src.AUTH)['cards']
    groups = Counter()
    collisions = {}
    no_safe = []
    outcomes = {}
    for index in range(192):
        observations = [records[index, action] for action in ARMS]
        safe = [x['outcome'] == 'arrival' and min(x['gap']) >= .05 for x in observations]
        assert safe == [x['clear'] for x in observations]
        shift = cards[f'L{index:02d}']['long_shift']
        groups[shift, sum(safe)] += 1
        if not any(safe):
            no_safe.append(index)
        contact = [row['arm'] for row in observations if row['outcome'] == 'collision']
        if contact:
            collisions[index] = contact
            assert shift == .04 and not any(safe)
            assert all(row['contact'] == 1 for row in observations if row['outcome'] == 'collision')
        outcomes[index] = [min(row['gap']) * 1000 for row in observations]
    assert sum(map(len, collisions.values())) == checked['physical']['totals']['collision'] == 18
    assert set(collisions) == {61, 63, 95, 119, 176, 183, 191}
    shared = [i for i, arms in collisions.items() if len(arms) == 3]
    assert len(shared) == 5 and not set(shared).intersection(checked['sets']['active'])
    correct = audit['summary']['clean']['scores']['all']['joint']['active']['full']
    active = set(checked['sets']['active']).intersection(no_safe)
    hits = active.difference(correct['miss'], correct['ties'])
    assert (len(no_safe), len(active), len(hits)) == (109, 103, 101)
    assert checked['sets']['unique'] == [162] and checked['sets']['low_nominal'] == [66,108,110]
    return dict(collision_arms=collisions, triple_collision=shared, none_safe=no_safe,
                active_none_safe=sorted(active), correct_none_safe=sorted(hits),
                n_safe_by_group={str(k): [groups[k,n] for n in range(4)] for k in (0.,.04)},
                minima_mm={i: outcomes[i] for i in sorted(set(collisions) | {2,9,32,52,162})})

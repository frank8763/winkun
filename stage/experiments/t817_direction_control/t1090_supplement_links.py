"""Reconcile published rows across S2-S10. No import from an archive or model call."""
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

def require(test, reason):
    if not test:
        raise ValueError(reason)

def unique(z):
    require(len(z.namelist()) == len(set(z.namelist())), 'Repeated archive member')

def loader(source):
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            unique(z)
            content = {n: z.read('Review/Supplement_S%d.zip' % n) for n in range(2, 11)}
    else:
        content = {n: (source / ('Supplement_S%d.zip' % n)).read_bytes() for n in range(2, 11)}
    for n, raw in content.items():
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            unique(z)
            names = [s for s in z.namelist() if s.startswith('SHA256SUMS')]
            require(len(names) == 1, 'Missing or ambiguous manifest')
            seen = set()
            for line in z.read(names[0]).decode().splitlines():
                digest, name = line.split(None, 1)
                name = name.strip()
                require(name not in seen, 'Duplicate manifest entry')
                seen.add(name)
                require(hashlib.sha256(z.read(name)).hexdigest() == digest, (n, name))
            require(seen == set(z.namelist()) - set(names), 'Incomplete manifest')
    def read(n, stem):
        with zipfile.ZipFile(io.BytesIO(content[n])) as z:
            return json.loads(z.read(stem + '.json'))
    return read

def crosscheck(read):
    two = read(2, 'records')
    three = read(3, 'evidence')
    require(two['model'] == three['model'], 'S2 and S3 regression coefficients')
    for j, (name, size) in enumerate([('eight_layouts', 64), ('two_layouts', 8)]):
        a, b = two[name], three['stress'][j]
        require(len(a) == len(b) == size, name)
        for i in range(size):
            require(a[i]['id'] == b[i]['id'] == i, (name, i, 'row'))
            require([a[i]['arms'][k] for k in 'UA'] == b[i]['arms'], (name, i, 'arm'))
    print('S2 and S3 share 72 starts and 144 U/A outcome records.')
    four = read(4, 'panel')['development']
    calibration = read(5, 'panel')['calibration']
    seven = read(7, 'motion')
    eight = read(8, 'inputs')['groups']
    nine = read(9, 'inputs')['groups']
    ten = read(10, 'records')
    expected = read(10, 'expected')
    outer = [r for block in four[:3] for r in block['outer']]
    full = {(r['index'], r['component']): r for r in four[3]['internal']}
    require(len(full) == len(four[3]['internal']) == 192 * 6, 'Component index')
    dev = ten['dev']
    require(len(outer) == len(dev) == len(calibration) == len(two['development']) == 192, 'Development size')
    exceptions = []
    print('Development rows where future-only qualification omits a prior breach')
    print('global batch row   rear-history mm  extra actions')
    for i in range(192):
        s = two['development'][i]
        require((s['batch'], s['id']) == divmod(i, 64), (i, 'batch'))
        m = [full[i,k]['measured'] for k in range(6)]
        require(m[2:] == calibration[i]['truth'], (i, 'S4 vs S5 future components'))
        future, whole = [], []
        for j, arm in [(2, 'U'), (4, 'A')]:
            arrived = full[i, j]['arrival_or_history']
            require(arrived == full[i, j+1]['arrival_or_history'], (i, arm))
            future.append(arrived and min(m[j:j+2]) >= .05)
            whole.append(future[-1] and min(m[:2]) >= .05)
        require(whole == outer[i]['truth'] == s['observed'] == dev[i]['truth'], (i, 'observed'))
        if future != whole:
            extra = ''.join(k for k, f, w in zip('UA', future, whole) if f and not w)
            require(m[1] < .05 <= m[0], (i, 'limiting history'))
            exceptions.append((i, extra))
            print('%6d %5d %3d %17.4f  %s' % (i, s['batch'], s['id'], 1000*m[1], extra))
    require(exceptions == [(119,'UA'), (127,'UA'), (131,'A')], 'Future-only discrepancies')
    print('All 192 U/A development labels match when shared history is included.')
    max_error = 0.
    for panel, source, outcome in [('dev','dev',None),('H1','T1071','retrospective'),('H2','T1073','independent')]:
        v = seven['panels'][source] if outcome else seven['development']
        u, t = eight[source], nine[source]
        x = ten['panels'][panel] if outcome else dev
        n = 64 if outcome else 192
        require(len(x) == len(v['truth']) == len(u['y']) == len(t['labels']) == n, panel)
        require(v['truth'] == u['truth'] == t['truth'], (panel, 'S7-S9 truth'))
        require(v['features'] == u['x'], (panel, 'S7-S8 features'))
        require(t['score'] == [row['scores']['Multi'] for row in x], (panel, 'S9-S10 Multi'))
        if outcome:
            six = read(6, outcome + '_outcomes')
            require(len(six) == n, panel)
            require(v['measured'] == u['measured'] == [row['observed'] for row in x], (panel, 'minimum'))
        target = v['target'] if outcome else v['truth_x']
        require(len(target) == n, panel)
        for i, row in enumerate(x):
            path = target[i][:12]
            require(len(path) == len(t['labels'][i]) == 12 and path == u['y'][i], (panel, i, 'travel'))
            if outcome:
                # S6 physical arms are C,B,A,U, its pose targets are U,A.
                arms = [six[i]['arms'][j] for j in (3, 2)]
                measured = [min(a['gaps']) for a in arms]
                require(measured == row['observed'], (panel,i,'S6 minimum'))
                require([a['arrive'] for a in arms] == row['arrived'], (panel,i,'S6 arrival'))
                require(1000*measured[0] == t['observed'][i]['whole_mm'], (panel,i,'S9 mm'))
                labels = [a['arrive'] and min(a['gaps']) >= .05 for a in arms]
                other = [pose[0] for pose in six[i]['target'][0]]
            else:
                labels, other = row['truth'], row['target']
            require(len(other) == 12 and labels == v['truth'][i], (panel,i,'labels'))
            for j in range(12):
                cumulative = math.fsum(a[0] for a in t['labels'][i][:j+1])
                max_error = max(max_error, abs(cumulative-1000*path[j]), abs(1000*(path[j]-other[j])))
    require(max_error < 1.e-9, 'Travel mismatch in mm')
    print('320 starts, 640 action labels, 640 Multi scores and 3840 longitudinal positions checked.')
    print('Maximum discrepancy in cumulative position (mm) %.3g' % max_error)
    for panel in ('H1','H2'):
        rows = ten['panels'][panel]
        saved = expected['late'][panel]['9']
        forecasts = ten['late'][panel]['cuts']['9']
        truth = [r['arrived'][0] and r['observed'][0] >= .05 for r in rows]
        decision = {}
        print(panel, 'at 5.4 s across all 64 U starts')
        for name in ('Cruise','Predict'):
            allowed = [x > .05 + 1.e-12 for x in forecasts[name]['bound']]
            require(len(allowed) == 64, name)
            lost = [i for i in range(64) if truth[i] and not allowed[i]]
            unsafe = [i for i in range(64) if not truth[i] and allowed[i]]
            check = saved[name]['U']
            require(lost == check['missed'] and unsafe == check['incorrect'], (panel,name,'errors'))
            decision[name] = allowed
            print(name, 'correct',64-len(lost)-len(unsafe),'missed',lost,'false',unsafe)
        changed = [i for i in range(64) if decision['Cruise'][i] != decision['Predict'][i]]
        require(changed == ([3] if panel == 'H1' else [7,27,31,50]), (panel,'discordant rows'))
        print('ID   measured     Cruise    Predict  in mm')
        for i in changed:
            require(decision['Predict'][i] and not decision['Cruise'][i], (panel,i))
            print('L%02d %10.4f %10.4f %10.4f' % (i, 1000*rows[i]['observed'][0],
                    1000*forecasts['Cruise']['bound'][i], 1000*forecasts['Predict']['bound'][i]))
        if panel == 'H2':
            require(seven['panels']['T1073']['policy'][27:32:4] == [0,1], 'controller labels')
            measured = [1000*rows[i]['observed'][0] for i in (27,31)]
            scores = [1000*forecasts['Predict']['bound'][i] for i in (27,31)]
            print('L31 minus L27, observed %.4f mm, adjusted score %.4f mm, mean score error %+.4f mm' %
                  (measured[1]-measured[0], scores[1]-scores[0], (sum(scores)-sum(measured))/2))
    print('PASS. Derived records only. No models, simulation or control decisions executed.')

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Pass the review ZIP or a directory containing Supplement_S2.zip through Supplement_S10.zip.')
    crosscheck(loader(Path(sys.argv[1])))

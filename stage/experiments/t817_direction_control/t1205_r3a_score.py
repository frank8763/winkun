"""T1205-R3A sealed-array-only scoring recovery.
The parent T1205-R3 directory is immutable. No prediction or projection is run.
"""
from t1178_control import *
from t1205_r2_inputs import archive
from t1205_r3 import methods, critical, focus
from t1165_compare import match
import gzip, math, numpy as np, re

O = R/'t1205_body_yaw_rear_tilt_r3a_score'
PARENT = R/'t1205_body_yaw_rear_tilt_r3'
GRID = R/'t1167_train_capture'
MODEL = R/'t1128_factory/ASSEMBLY_CONTRACT.json'
PROTOCOL = D/'T1205_R3A_SEALED_SCORE_PROTOCOL.md'
SCRIPT = Path(__file__).resolve()
BASE = dict(native_trajectories=0, live_policy_queries=0, optimizer_steps=0,
            actor_updates=0, q_hat_fit=False, risk_head_fit=False,
            actor_gate='NO-GO', closed_loop_benefit='NOT_MEASURED',
            remote='NOT_VERIFIED', new_layouts=0, holdout_rows=0)


def parent_files():
    return sorted(p for p in PARENT.iterdir() if p.is_file())


def parent_manifest():
    return {rel(p): sha(p) for p in parent_files()}


def verify_parent(manifest):
    for name, h in manifest.items():
        p = ROOT/name
        assert p.is_file() and sha(p) == h, name
    reg = load(PARENT/'REGISTRATION.json')
    assert reg['task'] == 'T1205-R3' and reg['actor_gate'] == 'NO-GO'
    assert load(PARENT/'CHECK_BASE.json')['status'] == 'SEALED'
    assert load(PARENT/'CHECK_FIT.json')['status'] == 'SEALED'
    assert load(PARENT/'CHECK_GAP.json')['status'] == 'SEALED'
    assert not any((PARENT/x).exists() for x in
                   ('SCORE_INDEPENDENT.json','INDEPENDENT.json','RESULT_SUMMARY.json','CLOSEOUT.json'))
    for name, h in reg.get('pins', {}).items():
        p = ROOT/name
        assert p.is_file() and sha(p) == h, name
    for tag in ('COLD_INPUT','MAIN_INPUT','COLD_FIT','MAIN_FIT','COLD_GAP','MAIN_GAP'):
        d = load(PARENT/(tag+'.json'))
        for name, h in d.get('arrays', {}).items():
            assert sha(ROOT/name) == h, name


def freeze():
    prior = sha(S)
    assert sha(PROTOCOL) == sha(PROTOCOL)
    reg = load(PARENT/'REGISTRATION.json')
    manifest = parent_manifest()
    verify_parent(manifest)
    ids = set()
    for p in PARENT.glob('*.json'):
        try:
            d = load(p)
        except Exception:
            continue
        if d.get('pid') and d.get('ticks'):
            ids.add((d['pid'], d['ticks']))
    src = reg['source']
    names = sorted(src['files']['grid'])
    assert len(names) == 572
    label_hashes = {}
    for n in names:
        q = (ROOT/src['files']['grid'][n]).with_name('ticks.jsonl.gz')
        assert q.parent.name == n and GRID in q.parents
        label_hashes[rel(q)] = sha(q)
    pins = {
        rel(PROTOCOL): sha(PROTOCOL),
        rel(SCRIPT): sha(SCRIPT),
        rel(D/'T1205_R3_RESIDUAL_PROTOCOL.md'): sha(D/'T1205_R3_RESIDUAL_PROTOCOL.md'),
        rel(E/'t1205_r3.py'): sha(E/'t1205_r3.py'),
        rel(E/'t1205_io.py'): sha(E/'t1205_io.py'),
        rel(E/'t1205_r2_inputs.py'): sha(E/'t1205_r2_inputs.py'),
        rel(E/'t1205_cold.py'): sha(E/'t1205_cold.py'),
        rel(E/'t1205_hot_fixed.py'): sha(E/'t1205_hot_fixed.py'),
        rel(PARENT/'REGISTRATION.json'): sha(PARENT/'REGISTRATION.json'),
    }
    return pins, ids, dict(parent_manifest=manifest, label_hashes=label_hashes,
                            source=src, parent_registration=sha(PARENT/'REGISTRATION.json'),
                            prior_parent_status=reg.get('prior_status'))


def assert_inputs(reg):
    verify(reg['pins'])
    verify_parent(reg['source']['parent_manifest'])
    for name, h in reg['source']['label_hashes'].items():
        assert sha(ROOT/name) == h, name
    assert load(PARENT/'CHECK_GAP.json')['status'] == 'SEALED'


def first_hit(d):
    ix = np.flatnonzero((d <= 0).any(axis=1))
    return int(ix[0] + 1) if len(ix) else 0


def read_labels(src):
    """Decode only post-seal step/time/qpos/contact labels."""
    names = sorted(src['files']['grid'])
    buf = np.zeros((len(names), 300, 13), dtype=float)
    buf[:, :, 3] = 1.0
    lengths, events = [], []
    for i, n in enumerate(names):
        if i % 60 == 0:
            health()
        p = (ROOT/src['files']['grid'][n]).with_name('ticks.jsonl.gz')
        with gzip.open(p, 'rb') as f:
            prev = None
            k = 0
            for k, row in enumerate(f, 1):
                if k < 600:
                    continue
                assert k <= 900
                assert int(re.search(rb'"step":(\d+)', row)[1]) == k
                assert abs(float(re.search(rb'"time":([-+0-9.eE]+)', row)[1]) - k/500) < 1e-10
                if prev is not None:
                    v = prev.partition(b'"qpos":[')[2].partition(b']')[0]
                    z = np.fromstring(v, sep=',', count=13)
                    assert z.shape == (13,)
                    buf[i, k-601] = z
                prev = row
        assert 600 < k <= 900
        lengths.append(k-600)
        end = json.loads(prev)
        contact = tuple(end['contact'])
        event = {(): 'none', ('real_circle_obs_0',): 'front',
                 ('real_circle_obs_1',): 'rear'}[contact]
        assert end['status'] == ('timeout' if event == 'none' else 'collision')
        events.append(event)
    assert sum(lengths) + 600*len(names) == 482808
    return buf, np.asarray(lengths, dtype=np.int64), events


def score_route(reg, route, cold):
    assert_inputs(reg)
    src = reg['source']['source']
    q, L, events = read_labels(src)
    _, baseq = archive(True)
    baseq = baseq[:, :300]
    pred = np.load(PARENT/(route+'_FIT_prediction.npy'), allow_pickle=False)
    gaps = np.load(PARENT/(route+'_GAP_distances.npy'), allow_pickle=False)
    assert pred.shape == (572,300,10) and gaps.shape == (5,572,300,2)
    model = load(MODEL)
    calc = __import__('t1205_cold' if cold else 't1205_hot_fixed')
    truth = calc.channels(q, model)
    base = calc.channels(baseq, model)
    joint = base + pred
    assert truth.shape == base.shape == joint.shape == (572,300,10)
    groups = {
        'all': np.arange(572),
        'complete': np.flatnonzero(L == 300),
        'last_rear': np.flatnonzero((np.asarray(events) == 'rear') & (L == 300)),
        'early_rear': np.flatnonzero((np.asarray(events) == 'rear') & (L < 300)),
        'front': np.flatnonzero(np.asarray(events) == 'front'),
        'complete_none': np.flatnonzero((np.asarray(events) == 'none') & (L == 300)),
    }
    assert [len(groups[k]) for k in ('last_rear','early_rear','front','complete_none')] == [5,144,44,379]
    methods_out = {}
    names = sorted(src['files']['grid'])
    for mi, method in enumerate(methods):
        records = {}
        for i, n in enumerate(names):
            hp = first_hit(gaps[mi, i, :L[i]])
            hf = first_hit(gaps[mi, i])
            expected = int(L[i]) if events[i] != 'none' else 0
            records[n] = dict(event=events[i], length=int(L[i]), prefix_hit=hp,
                full_hit=hf, miss=bool(events[i] != 'none' and hp == 0),
                early=bool(events[i] != 'none' and 0 < hp < expected),
                late=bool(events[i] != 'none' and hp > expected),
                false_prefix=bool(events[i] == 'none' and hp > 0),
                false_full=bool(events[i] == 'none' and hf > 0))
        counts = {}
        for g, ix in groups.items():
            rr = [records[names[i]] for i in ix]
            counts[g] = dict(n=len(rr), miss=sum(r['miss'] for r in rr),
                early=sum(r['early'] for r in rr), late=sum(r['late'] for r in rr),
                false_prefix=sum(r['false_prefix'] for r in rr),
                false_full=sum(r['false_full'] for r in rr))
        methods_out[method] = dict(counts=counts, records=records)
    components = {}
    mask_all = np.arange(300)[None,:] < L[:,None]
    for g, ix in groups.items():
        mask = np.arange(300)[None,:] < L[ix,None]
        for ch in (0,1,5,9):
            a = (base[ix,:,ch] - truth[ix,:,ch])[mask]
            b = (joint[ix,:,ch] - truth[ix,:,ch])[mask]
            components.setdefault(g, {})[str(ch)] = dict(
                base_mae=float(np.abs(a).mean()), base_rmse=float(np.sqrt(np.mean(a*a))),
                joint_mae=float(np.abs(b).mean()), joint_rmse=float(np.sqrt(np.mean(b*b))),
                improved_mae=bool(np.abs(b).mean() < np.abs(a).mean() - 1e-10),
                improved_rmse=bool(np.sqrt(np.mean(b*b)) < np.sqrt(np.mean(a*a)) - 1e-10))
    focus_rows = {n: methods_out['joint']['records'][n] for n in focus
                  if n in methods_out['joint']['records']}
    return dict(names=names, events=events, lengths=L.tolist(), methods=methods_out,
                components=components, labels_read=True, grid_rows=572,
                score_route='sealed_arrays', focus=focus_rows)


def recursive_match(x, y, stat, path=''):
    if isinstance(x, dict):
        assert isinstance(y, dict) and x.keys() == y.keys(), path
        for k in x: recursive_match(x[k], y[k], stat, path+'/'+str(k))
    elif isinstance(x, list):
        assert isinstance(y, list) and len(x) == len(y), path
        for i, (a,b) in enumerate(zip(x,y)): recursive_match(a,b,stat,path+'/'+str(i))
    elif isinstance(x, float):
        assert math.isfinite(x) and math.isfinite(y) and abs(x-y) <= 1e-9, (path,x,y)
        stat['numeric'] += 1; stat['max_error'] = max(stat['max_error'], abs(x-y))
    else:
        assert x == y, (path,x,y); stat['exact'] += 1


def run_role(role):
    out = start(role)
    reg = load(O/'REGISTRATION.json')
    if role in ('COLD_SCORE','MAIN_SCORE'):
        route = 'COLD' if role.startswith('COLD') else 'MAIN'
        result = score_route(reg, route, route == 'COLD')
        put(O/(role+'_RESULT.json'), result)
        finish(out, role, 'SCORED_AFTER_SEAL', result_sha=sha(O/(role+'_RESULT.json')),
               labels_read=True, grid_labels=True, physics=0, policy_queries=0)
        return
    if role == 'CHECK_SCORE':
        assert_inputs(reg)
        cold = load(O/'COLD_SCORE_RESULT.json'); main = load(O/'MAIN_SCORE_RESULT.json')
        st = dict(exact=0, numeric=0, max_error=0.)
        recursive_match(cold, main, st)
        put(O/'SCORE_INDEPENDENT.json', dict(cold=cold, main=main, comparison=st, labels_read=True))
        finish(out, role, 'SCORE_MATCH', score_sha=sha(O/'SCORE_INDEPENDENT.json'),
               comparison=st, labels_read=True, grid_labels=True, physics=0, policy_queries=0)
        return
    if role == 'RESULT':
        assert_inputs(reg)
        score = load(O/'SCORE_INDEPENDENT.json')
        cold = score['cold']; joint = cold['methods']['joint']['counts']
        focus_rows = cold['focus']
        bkeys = [k for k in focus_rows if any(f'-B{x}' in k for x in ('1106','1107','1128'))]
        selected = {k: focus_rows[k] for k in bkeys}
        false_full = [k for k,v in cold['methods']['joint']['records'].items()
                      if v['event'] == 'none' and v['full_hit'] > 0]
        last_miss = [k for k,v in cold['methods']['joint']['records'].items()
                     if v['event'] == 'rear' and v['length'] == 300 and v['prefix_hit'] == 0]
        all_improved = all(v['joint_mae'] < v['base_mae']-1e-10 and
                           v['joint_rmse'] < v['base_rmse']-1e-10
                           for v in cold['components']['all'].values())
        gate = (joint['last_rear']['miss'] == 0 and joint['last_rear']['false_prefix'] == 0 and
                joint['last_rear']['false_full'] == 0 and not false_full and all_improved)
        summary = dict(status='SCIENTIFIC_SCORE_COMPLETE', joint_gate=gate,
            score_sha=sha(O/'SCORE_INDEPENDENT.json'), focus=selected,
            last_rear_misses=last_miss, complete_negative_false_full=false_full,
            joint_counts=joint, components=cold['components'], labels_read=True,
            actor_gate='NO-GO', training_authorized=False, q_hat_fit=False,
            risk_head_fit=False, optimizer_steps=0, actor_updates=0,
            closed_loop_benefit='NOT_MEASURED', physical_steps=0,
            policy_queries=0)
        put(O/'RESULT_SUMMARY.json', summary)
        finish(out, role, 'SCIENTIFIC_SCORE_COMPLETE', summary_sha=sha(O/'RESULT_SUMMARY.json'),
               score_sha=summary['score_sha'], joint_gate=gate, labels_read=True,
               grid_labels=True, physics=0, policy_queries=0)
        return
    raise AssertionError(role)


def launch_r3a():
    prior = sha(S)
    signal.signal(signal.SIGALRM, timeout); signal.alarm(150)
    with locked():
        initial = health(); assert not O.exists(); assert sha(S) == prior
        pins, ids, source = freeze(); verify(pins); retire(ids)
        reg = dict(**BASE, task='T1205-R3A', protocol=rel(PROTOCOL), prior_status=prior,
                   pins=pins, retired=sorted(ids), admission=initial,
                   details=dict(MiB=160, seconds=1200, physics_limit=0,
                                policy_queries_limit=0, labels_read_after_seal=True,
                                parent='T1205-R3', tolerance=1e-9), locks=[rel(p) for p in LOCKS],
                   source=source, roles=['COLD_SCORE','MAIN_SCORE','CHECK_SCORE','RESULT'], **who())
        O.mkdir(); put(O/'REGISTRATION.json', reg); rh=sha(O/'REGISTRATION.json')
        completed = {}
        try:
            for role in reg['roles']:
                signal.alarm(0); assert sha(S) == prior and not (O/'STOP').exists()
                verify(pins); verify(completed); verify_parent(source['parent_manifest'])
                before = health(); put(O/(role+'_START.json'), dict(**before, registration=rh,
                    code_sha256=sha(SCRIPT)))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=DEVICE if role == 'MAIN_SCORE' else '',
                    CUDA_CACHE_DISABLE='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0',
                    STAGE_EVIDENCE_DIR=str(O), STAGE_REG_HASH=rh, STAGE_ROLE=role,
                    STAGE_RUN_ROOT=str(R.parent))
                signal.alarm(150)
                subprocess.run([sys.executable,'-B',str(SCRIPT),'--role',role], env=env,
                               check=True, timeout=150)
                target = O/(role+'.json'); raw = load(target); retire([(raw['pid'],raw['ticks'])])
                assert raw['role'] == role and raw['registration'] == rh and raw['cpu'] == [14]
                assert all(raw[k] == v for k,v in BASE.items())
                completed[rel(target)] = sha(target)
                for k in (role+'_RESULT.json','SCORE_INDEPENDENT.json','RESULT_SUMMARY.json'):
                    p = O/k
                    if p.exists(): completed[rel(p)] = sha(p)
                print(role, raw['status'], flush=True)
            signal.alarm(150); verify(pins); verify(completed); assert sha(S) == prior
            put(O/'CLOSEOUT.json', dict(**BASE, **health(), registration=rh, completed=completed,
                attempts={r:1 for r in reg['roles']}, bytes_before_close=bytes_used(O)))
        except BaseException:
            put(O/('FAILURE_'+str(time.time_ns())+'.json'), dict(phase=role,
                trace=traceback.format_exc(), **BASE, **who()))
            raise
        finally:
            signal.alarm(0)

if __name__ == '__main__':
    if '--role' in sys.argv:
        run_role(sys.argv[sys.argv.index('--role')+1])
    else:
        launch_r3a()

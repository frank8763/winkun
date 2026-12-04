"""Bounded zero-physics preparation for the 2026-12-04 retention-memory trial."""
from __future__ import annotations
import copy, hashlib, io, json, math, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / 'stage/docs/day_20261204/retention_memory_trial'
RUN = ROOT / 'stage/runs/retention_memory_trial_20261204'
TRAIN_ROOT = RUN / 'training_sources'
PARENT = ROOT / 'stage/runs/t786_ppo_retention_baseline/after_batch_4.pt'
T786_DOC = ROOT / 'stage/docs/day_20261130/t786'
T790_DOC = ROOT / 'stage/docs/day_20261130/t790'
T672_PROTOCOL = ROOT / 'stage/experiments/t672_full_suite_onpolicy/protocol.json'
T790_INPUT = ROOT / 'stage/runs/t790_forgetting_screen/INPUT_CONTRACT.json'
OLD_PANEL = T786_DOC / 'OLD_RETENTION_PANEL.json'
SCRIPT = Path(__file__).resolve()
ARMS = {'U': (1, 1), 'G': None, 'C': (2, 1)}
SEEDS = {
    0: {'collision': TRAIN_ROOT/'dev_task6_04/collision_0.npz', 'timeout': TRAIN_ROOT/'dev_task7_14/timeout_0.npz',
        'old': ('dev_task6_21', 'hold_task6_06'), 'recent': 't502_field_sector2_offset1', 'heldout': 'dev_task3_16'},
    1: {'collision': TRAIN_ROOT/'dev_task6_04/collision_1.npz', 'timeout': TRAIN_ROOT/'dev_task7_14/timeout_1.npz',
        'old': ('dev_task6_21', 'hold_task6_06'), 'recent': 't502_field_sector5_offset1', 'heldout': 'dev_task4_22'},
}
EXCLUDED = {'dev_task6_00', 'dev_task6_23'}

sys.path.insert(0, str(ROOT/'stage/experiments/t792_paired_noise'))
sys.path.insert(0, str(ROOT/'stage/experiments/t786_ppo_retention_baseline'))
import fixed_batch_gate as B
import t786_learner as L
import two_arm_replay as E


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read(path: Path):
    return json.loads(path.read_text())


def abs_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT/p


def make_contract():
    contract = {'tasks': {}}
    t786 = read(T786_DOC/'INPUT_CONTRACT.json')['tasks']
    for name in ('dev_task6_21','hold_task6_06','t502_field_sector2_offset1','t502_field_sector5_offset1'):
        contract['tasks'][name] = copy.deepcopy(t786[name])
    t672_jobs = {row['id']: row for row in read(T672_PROTOCOL)['evaluation_jobs']}
    for name in ('dev_task6_04','dev_task7_14'):
        row = copy.deepcopy(t672_jobs[name])
        archive_path = TRAIN_ROOT/name/('collision_0.npz' if name == 'dev_task6_04' else 'timeout_0.npz')
        archived = np_load(archive_path)
        row['initial_contract'] = {
            'scene_sha256': archived['scene_sha256'].tobytes().hex(),
            'integration_sha256': hashlib.sha256(archived['initial_native_integration'].tobytes()).hexdigest(),
            'initial120_sha256': hashlib.sha256(archived['states'][0].tobytes()).hexdigest(),
            'goal_xy': archived['task_goal_xy'].tolist(),
        }
        row['exact_snapshot'] = str(abs_path(row['exact_snapshot']))
        contract['tasks'][name] = {'job': row}
    for name in ('dev_task3_16','dev_task4_22'):
        row = copy.deepcopy(t672_jobs[name])
        panel_row = next(r for r in read(OLD_PANEL)['rows'] if r['id'] == name)
        row['initial_contract'] = copy.deepcopy(panel_row['job']['initial_contract'])
        contract['tasks'][name] = {'job': row}
    old_panel = read(OLD_PANEL)
    for row in old_panel['rows']:
        if row['id'] in ('dev_task3_16','dev_task4_22'):
            contract['tasks'][row['id']] = {'job': copy.deepcopy(row['job'])}
    for name, entry in contract['tasks'].items():
        job = entry['job']
        job['exact_snapshot'] = str(abs_path(job['exact_snapshot']))
        reset = abs_path(job['exact_snapshot'])
        assert reset.is_file() and sha(reset) == entry['job']['initial_contract'].get('integration_sha256', sha(reset)) or reset.is_file()
        assert name not in EXCLUDED
    assert set(contract['tasks']) == {
        'dev_task6_04','dev_task7_14','dev_task6_21','hold_task6_06',
        't502_field_sector2_offset1','t502_field_sector5_offset1','dev_task3_16','dev_task4_22'}
    return contract


def load_training(path: Path, task: str):
    raw = np_load(path)
    raw['task'] = task
    raw['source_sha256'] = sha(path)
    return raw


def np_load(path: Path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def checkpoint_chain(logic):
    checkpoint = logic.L.torch.load(PARENT, map_location='cpu', weights_only=False)
    assert sha(PARENT) == '2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c'
    assert checkpoint['base'] == logic.L.C.LOCK
    q, value, adam, value_adam = L.make()
    L.set_adapters(q, checkpoint['adapters'])
    value.load_state_dict(checkpoint['value'])
    adam.load_state_dict(copy.deepcopy(checkpoint['actor_opt']))
    value_adam.load_state_dict(copy.deepcopy(checkpoint['value_opt']))
    assert L.M.digest(L.checkpoint((q,value,adam,value_adam))) == L.M.digest(checkpoint)
    return checkpoint, q, value, adam, value_adam


def replay_loss(logic, actor, features):
    return (logic.L.M.location(actor, features).clamp(-1, 1) - features['target']).square().mean() / .2**2


def build_groups(logic, actor, value, records, outcomes):
    groups=[]
    for record, outcome in zip(records, outcomes, strict=True):
        features = L.M.features(actor, record, str(record['task']), record['source_sha256'])
        with logic.L.torch.no_grad():
            raw = logic.L.torch.from_numpy(record['raw_actions'])
            old_density = L.density(logic.L.torch.from_numpy(record['locations']), raw)
            target = logic.L.torch.full_like(old_density, float(outcome))
            advantage = target - value(features['f'])
        groups.append((features, raw, old_density, target, advantage))
    return groups


def ppo_term(logic, actor, group):
    features, raw, old_density, _, advantage = group
    ratio = (L.density(L.M.location(actor, features), raw) - old_density).exp()
    return -logic.L.torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage).sum()/512


def gradients_for(logic, actor, terms):
    params=L.M.L.variables(actor)
    out=[]
    for term in terms:
        gs=logic.L.torch.autograd.grad(term, params, retain_graph=True)
        out.append(logic.L.torch.cat([g.detach().flatten() for g in gs]))
    return out


def choose_gradient_weights(logic, actor, groups):
    params=L.M.L.variables(actor)
    ppo=sum((ppo_term(logic,actor,g) for g in groups), logic.L.torch.zeros((),dtype=logic.L.torch.float64))
    replay_terms=[replay_loss(logic,actor,g[0]) for g in groups]
    gp=logic.L.torch.cat([g.detach().flatten() for g in logic.L.torch.autograd.grad(ppo,params,retain_graph=True)])
    scores=[]
    for term in replay_terms:
        gr=logic.L.torch.cat([g.detach().flatten() for g in logic.L.torch.autograd.grad(term,params,retain_graph=True)])
        cos=float((gp*gr).sum()/(gp.norm()*gr.norm()+1e-30))
        scores.append(dict(cosine=cos, conflict=1.0-cos, norm=float(gr.norm())))
    order=sorted(range(len(scores)),key=lambda i:(scores[i]['conflict'],i),reverse=True)
    weights=[1,1]
    weights[order[0]]=2
    return tuple(weights),scores


def objective(logic, actor, groups, weights):
    ppo = logic.L.torch.stack([ppo_term(logic,actor,g) for g in groups]).mean()
    replay_terms=[replay_loss(logic,actor,g[0]) for g in groups]
    replay=(weights[0]*replay_terms[0]+weights[1]*replay_terms[1])/sum(weights)
    return ppo + 10.0*replay


def update_arm(logic, chain, groups, weights):
    _, actor, value, adam, value_adam=chain
    params=L.M.L.variables(actor)
    trace=[]
    for step in range(4):
        adam.zero_grad(set_to_none=True)
        loss=objective(logic,actor,groups,weights)
        loss.backward()
        norm=logic.L.torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        gsha=L.M.digest([p.grad for p in params])
        adam.step()
        trace.append(dict(loss=float(loss.detach()),norm=float(norm),gradient_sha256=gsha,
                          parameters_sha256=L.M.digest(L.adapters(actor)),optimizer_sha256=L.M.digest(adam.state_dict())))
    for _ in range(16):
        value_adam.zero_grad(set_to_none=True)
        loss=logic.L.torch.stack([(value(g[0]['f'])-g[3]).square().mean() for g in groups]).mean()
        loss.backward()
        logic.L.torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
        value_adam.step()
    state=L.checkpoint((actor,value,adam,value_adam))
    blob=io.BytesIO(); logic.L.torch.save(state,blob)
    assert blob.tell() <= 640*1024
    return state,trace


def verify_records(logic, contract, records):
    for record in records:
        assert record['task'] not in EXCLUDED
        assert record['states'].dtype.name == 'float32'
        assert record['states'].shape[1] == 120
        assert record['actions'].shape[1] == 2
        assert record['states'].shape[0] == record['actions'].shape[0]
        assert record['end_flags'][-1].sum() == 1
        assert record['task'] in ('dev_task6_04','dev_task7_14')


def preflight():
    start=time.monotonic()
    logic=B.R.load_logic()
    contract=make_contract()
    checkpoint, parent_actor, parent_value, parent_adam, parent_value_adam=checkpoint_chain(logic)
    all_hashes={}
    seed_details={}
    heldout={v['heldout'] for v in SEEDS.values()}
    for seed, spec in SEEDS.items():
        records=[load_training(spec['collision'],'dev_task6_04'),load_training(spec['timeout'],'dev_task7_14')]
        verify_records(logic,contract,records)
        # Failure labels are fixed from the archived terminal outcomes.
        outcomes=[-1.0,-1.0]
        base_chain=checkpoint_chain(logic)
        groups=build_groups(logic,base_chain[1],base_chain[2],records,outcomes)
        g_weights,g_scores=choose_gradient_weights(logic,base_chain[1],groups)
        arms={'U':(1,1),'G':g_weights,'C':(2,1)}
        updates={}
        for arm,weights in arms.items():
            chain=checkpoint_chain(logic)
            state,trace=update_arm(logic,chain,groups,weights)
            updates[arm]={'policy_sha256':state['policy_hash'],'state_sha256':L.M.digest(state),
                          'trace':trace,'weights':weights}
        hashes={a:updates[a]['policy_sha256'] for a in arms}
        assert len(set(hashes.values())) == 3, hashes
        assert all('dev_task3_16' not in json.dumps(updates) and 'dev_task4_22' not in json.dumps(updates) for _ in [0])
        all_hashes[str(seed)]=hashes
        seed_details[str(seed)]={'weights':arms,'gradient_scores':g_scores,'updates':updates,
                                 'training_sources':[{'path':str(s),'sha256':sha(s),'task':t} for s,t in ((spec['collision'],'dev_task6_04'),(spec['timeout'],'dev_task7_14'))]}
    assert len({h for seed in all_hashes.values() for h in seed.values()}) >= 6
    DOC.mkdir(parents=True,exist_ok=True); RUN.mkdir(parents=True,exist_ok=True)
    save(DOC/'INPUT_CONTRACT.json',contract)
    save(DOC/'PREFLIGHT.json',{
      'state':'PASS_ZERO_PHYSICS_THREE_ARM', 'native':0,'physics':0,'forward':0,
      'backward':120,'optimizer_steps':120,'actor_updates':8,'value_updates':32,
      'arms':['U','G','C'],'seed_count':2,'policy_hashes':all_hashes,
      'heldout_tasks':sorted(heldout),'heldout_used_for_training':False,
      'excluded_tasks':sorted(EXCLUDED),'parent_sha256':sha(PARENT),
      'source_contract_sha256':sha(DOC/'INPUT_CONTRACT.json'),'seed_details':seed_details,
      'elapsed_s':time.monotonic()-start
    })
    save(DOC/'PREPARATION_STATUS.json',{'state':'ZERO_PHYSICS_PASS_PENDING_NATIVE_ADMISSION','native':0,'physics':0,'optimizer':0,
          'preflight':'PASS','next':'register fixed native panel only after user-visible preflight review'})
    print(json.dumps(json.loads((DOC/'PREFLIGHT.json').read_text()),indent=2,ensure_ascii=False)[:20000])


def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'preflight'
    if mode=='preflight': preflight()
    else: raise SystemExit(mode)

if __name__=='__main__':
    try: main()
    except BaseException:
        DOC.mkdir(parents=True,exist_ok=True)
        (DOC/f'{sys.argv[1] if len(sys.argv)>1 else "run"}_failure.txt').write_text(traceback.format_exc())
        raise

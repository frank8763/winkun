"""Metadata-only preparation. Never import a model, optimizer, or simulator."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DOC = ROOT / 'stage/docs/day_20261126/t732'
OUT = ROOT / 'stage/runs/t732_full_network_td3'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    assert not path.exists(), ('Existing preparation preserved', str(path))
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def bound(job):
    raw = 1360 * ((job['case']['step_cap'] + 99) // 100) + 4488
    return raw + raw // 4096 + raw // 16384 + 65536


def main():
    assert not OUT.exists(), 'Scientific root already exists; do not duplicate'
    DOC.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'stage/runs/t727_joint_rehearsal/protocol.json'
    p = json.loads(source.read_text())
    reference = p['_study_data']
    assert sha(reference['path']) == reference['sha256']
    p.update(json.loads(Path(reference['path']).read_text()))
    jobs = p['training_original_jobs']
    assert len(jobs) == 12 and len({j['id'] for j in jobs}) == 12
    assert all(j.get('recovery_first', 0) == 0 for j in jobs)
    training_ids = [j['id'] for j in jobs]
    assert set(training_ids) <= set(p['training_ids'])
    assert set(training_ids).isdisjoint(p['validation_ids'])
    rounds = []
    for index in range(24):
        fresh = jobs * 2
        exact_positions = list(range((index % 2) * 6, (index % 2) * 6 + 6))
        rounds.append(dict(round=index, jobs=fresh, exact_positions=exact_positions,
            seeds=[[20261126732, index, k] for k in range(24)],
            critic_updates=128, actor_updates=64))
    panels = {k: p['panels'][k] for k in ('old403', 'exposed174', 'prospective24')}
    exposed_ids = {j['id'] for j in panels['exposed174']['jobs']}
    assert set(training_ids + p['validation_ids']) <= exposed_ids
    training_physics = sum(sum(j['case']['step_cap'] for j in r['jobs']) +
        sum(r['jobs'][i]['case']['step_cap'] for i in r['exact_positions']) for r in rounds)
    evaluation_physics = sum(sum(j['case']['step_cap'] for j in v['jobs'] + v['exact_jobs'])
                             for v in panels.values())
    raw_train = sum(sum(bound(j) for j in r['jobs']) +
        sum(bound(r['jobs'][i]) for i in r['exact_positions']) for r in rounds)
    raw_eval = sum(sum(bound(j) for j in v['jobs'] + v['exact_jobs']) for v in panels.values())
    used = sum(os.stat(Path(folder) / name).st_size for folder, _, files in os.walk(ROOT / 'stage/runs') for name in files)
    max_bytes = 1280 * 2**20
    storage = raw_train + raw_eval + 24 * 9 * 2**20 + 128 * 2**20
    assert storage < max_bytes
    assert used + max_bytes + 128 * 2**20 < int(9.5 * 2**30)
    ledger = json.loads((ROOT / 'stage/docs/weekend_20261120_23/LEDGER.json').read_text())
    commands = 24 * (24 + 6 + 14) + sum(len(v['jobs']) + len(v['exact_jobs']) + 14 for v in panels.values())
    # Six separately audited train children; at most four rounds per child.
    schedule = [dict(kind='train',round_start=4*i, rounds=4,main_seconds=1200,audit_seconds=450,close_seconds=60) for i in range(6)]
    schedule += [dict(kind='evaluate',panel=k,main_seconds=m,audit_seconds=a,close_seconds=60)
                 for k,m,a in [('old403',3000,360),('exposed174',2700,300),('prospective24',750,180)]]
    main_seconds = sum(s['main_seconds'] for s in schedule)
    audit_seconds = sum(s['audit_seconds'] for s in schedule)
    worst = 900 + 300 + main_seconds + audit_seconds + 60*len(schedule) + 300
    assert all(s['main_seconds'] + s['audit_seconds'] + 60 < 7200 for s in schedule)
    assert ledger['physics'] + training_physics + evaluation_physics < 1500000000
    assert ledger['commands'] + commands < 45000
    assert ledger['science_seconds'] + main_seconds + 900 + 300 < 180000
    assert ledger['audit_seconds'] + audit_seconds < 18000
    parsed = ast.parse((HERE / 'td3_core.py').read_text())
    assert not any(isinstance(n, ast.Attribute) and n.attr == 'data' for n in ast.walk(parsed))
    actor_count = (120+1)*128 + (128+1)*128 + (128+1)*2
    critic_count = 2*((122+1)*128 + (128+1)*128 + (128+1))
    assert (actor_count,critic_count) == (32258,64770)
    tasks = dict(training_ids=training_ids, validation_ids=p['validation_ids'],
        rounds=rounds, panels=panels, input_mean=p['input_mean'], input_scale=p['input_scale'])
    save(HERE / 'task_schedule_draft.json', tasks)
    draft = dict(state='DRAFT_PENDING_NEW_WINDOW_AND_FULL_PREFLIGHT', scientific_registered=False,
        scientific_launched=False, raw_sigma=[.2,.2], gamma_native=p['gamma_native'],
        task_schedule=dict(path=str(HERE/'task_schedule_draft.json'),sha256=sha(HERE/'task_schedule_draft.json')),
        full_actor_parameters=actor_count,full_twin_critic_parameters=critic_count,train_GRU=False,
        frozen_pretrained_policy=False, from_scratch=True, old_task_loss=False,
        train_fresh=576, train_exact=144, eval_fresh=601,
        eval_exact=sum(len(v['exact_jobs']) for v in panels.values()),
        max_physics=training_physics+evaluation_physics,max_commands=commands,
        formal_Actor_Adam_each=1536,formal_twin_Critic_Adam_each=3072,
        preflight_Actor_each=1,preflight_Critic_each=2,
        max_Actor_Adam_each=1537,max_Critic_Adam_each=3074,
        independent_roles=['live','shadow','independent'],old_4096_counters_unchanged=True,
        max_bytes=max_bytes,structural_upper_bytes=storage,observed_global_bytes=used,
        requested_admission_bytes=int(9.5*2**30),hard_global_bytes=10*2**30,
        reserve_margin_bytes=128*2**20,free_required_bytes=40*2**30,
        worst_seconds=worst,schedule=schedule,main_seconds=main_seconds,
        audit_seconds=audit_seconds,preparation_seconds=900,final_seconds=300,
        new_learning_window='PENDING_EXPLICIT_USER_TIME_AUTHORIZATION',
        new_storage_scope='PENDING_T732_SPECIFIC_AUTHORIZATION',
        actual_forward=0,actual_gradient_evaluations=0,actual_optimizer=0,actual_native=0)
    save(DOC/'PLAN_DRAFT.json',draft)
    save(DOC/'STATIC_PREFLIGHT.json',dict(state='PASS_METADATA_AND_SYNTAX_ONLY',
        no_detached_data_attribute=True,parameter_counts_formula_checked=True,
        fixed_task_schedule=True,physics_command_campaign_bounds_pass=True,
        structural_storage_fits_requested_limit=True,
        actual_forward=0,actual_gradient_evaluations=0,actual_optimizer=0,actual_native=0,
        required_runtime_preflight='PENDING_NEW_TIME_AUTHORIZATION',
        checked_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
    print(json.dumps({k:v for k,v in draft.items() if k not in ('schedule','task_schedule')},indent=2))


if __name__ == '__main__':
    main()

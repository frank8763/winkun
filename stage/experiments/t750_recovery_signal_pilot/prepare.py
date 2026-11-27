"""No physics/optimizer preflight of a fixed sampling qualification."""
from pathlib import Path
import importlib.util, sys, json, gzip, copy, time, os, subprocess, traceback, math
HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location('t750_prepare_controller', HERE/'run.py')
C = importlib.util.module_from_spec(s); s.loader.exec_module(C)
import acquisition_native as RN
A, np, torch = C.A, C.A.np, C.A.torch


def main():
    start = time.time(); C.old_stopped(); C.unit_stopped(C.UNIT)
    assert not C.OUT.exists() or not list(C.OUT.iterdir()); C.OUT.mkdir(exist_ok=True)
    original_stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_preparation_stop']; assert start < original_stop
    RN.Base.G._real_affinity(0, {15}); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a, **k):
        raise AssertionError('T750 preflight forbids native, gradients and optimizer')
    mujoco.mj_step = forbidden; torch.Tensor.backward = forbidden
    torch.autograd.grad = forbidden; torch.optim.Adam.step = forbidden
    p = C.read(C.ROOT/'stage/runs/t749_terminal_option_contract/protocol.json')
    p.update(C.read(p['_study_data']['path']))
    for k in ['inputs', 'input_stats', '_input_manifest', '_study_data', 'schedule']:
        p.pop(k, None)
    auth = C.read(C.DOC/'AUTHORIZATION.json'); p.update(auth)
    p.update(id='T750_RECOVERY_SIGNAL_PILOT', child_bytes=24*2**20, raw_sigma=[.05, .05])
    source = C.ROOT/'stage/runs/t749_terminal_option_contract/approach4'
    assert C.read(source/'audit.json')['state'] == 'PASS'
    assert C.read(C.ROOT/'stage/docs/weekend_20261127_29/t749/FINAL_CHECK.json')['state'] == 'VERIFIED_COMPLETE_ALL_STOPPED'
    rows = [json.loads(x) for x in gzip.decompress((source/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    controls = [r for r in rows if not r.get('exact') and r['job_id'] in p['training_ids']]
    assert len(controls) == 3
    model = C.read(C.ROOT/'stage/docs/day_20261127/rl_tree_navigation/PREPARATION.json')['models']['recovery_candidate']
    assert C.sha(model['path']) == model['sha256']
    q = A.frozen(p, model['path']); assert q.phash() == model['policy_hash']
    assert sum(v.numel() for v in q.replay_head.parameters()) == 20198
    p['evaluation_model'] = model
    files = {str(source/f) for f in ['summary.json', 'audit.json', 'cases.jsonl.gz']}
    files.add(model['path']); jobs = []; forwards = 0; max_slope = 0
    removed = ['normal_hidden_after', 'recovery_hidden_before', 'recovery_hidden_after',
        'normal_command', 'recovery_command', 'normal_raw', 'recovery_raw', 'normal_location', 'recovery_location']
    def log_ndtr(x):
        return math.log(.5*math.erfc(-float(x)/math.sqrt(2.)))
    for condition, row in enumerate(controls):
        assert time.time() < original_stop
        assert C.sha(row['path']) == row['sha256']; files.add(row['path'])
        a = RN.Base.C.E.N.S.arrays(row['path'])
        first = int(np.flatnonzero(a['tree_reason'] == 1)[0])
        assert first > 0 and not (np.abs(a['poses'][:first+1, :2]) > 7).any()
        job = copy.deepcopy(row['request']['job'])
        job.update(source_path=row['path'], source_sha256=row['sha256'], recovery_first=first)
        jobs.append(job)
        fixture = {k: v.copy() for k, v in a.items() if not k.startswith('tree_') and k not in removed}
        q = A.frozen(p, model['path']); q.sample = False; q.rng = None; q.reset_noise(); hidden = None; before = []
        with torch.no_grad():
            for i, x in enumerate(a['states']):
                before.append(np.zeros(64) if hidden is None else hidden[0, 0].numpy().copy())
                command, loc, hidden, _ = q.step(torch.tensor(x[None]), hidden); forwards += 1
                if i >= first:
                    assert np.array_equal(command[0].numpy(), a['actions'][i]), 'Frozen R50 must match the T749 committed suffix'
        fixture.update({k: np.asarray([r[k] for r in q.tape]) for k in q.tape[0]})
        fixture.update(hidden_before=np.asarray(before), last_hidden_after=hidden[0, 0].numpy().copy(),
            ownership=np.asarray(np.arange(len(a['states'])) < first, np.uint8),
            recovery_first=np.asarray(first, np.int64),
            source_prefix_actions=np.vstack([a['actions'][:first], np.zeros((len(a['states'])-first, 2), np.float32)]))
        rr = copy.deepcopy(row); rr.update(policy_hash=q.phash(), seed=None)
        rr['request'].update(model=model['path'], job=job)
        rr.update(array_hashes={k:A.digest(v) for k,v in fixture.items()}, array_digest=A.digest(fixture))
        RN.inspect(p, fixture, rr); forwards += len(a['states'])
        for key in ['source_prefix_actions', 'hidden_before', 'rewards']:
            bad = dict(fixture); bad[key] = bad[key].copy(); bad[key].reshape(-1)[0] += .001
            wrong = copy.deepcopy(rr); wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()}, array_digest=A.digest(bad))
            try: RN.inspect(p, bad, wrong)
            except AssertionError: pass
            else: raise AssertionError('Corrupt causal payload accepted: '+key)
        # Audit the conditional sampling law on saved actual inputs; this is not
        # asserted to be an on-policy physical sampled trajectory.
        q = A.frozen(p, model['path']); seed = [20261127750, condition, 0]
        q.rng = np.random.default_rng(np.random.SeedSequence(seed)); q.reset_noise(); hidden = None
        oracle = np.random.default_rng(np.random.SeedSequence(seed))
        edge = float(RN.F.M.P.L.EDGE)
        with torch.no_grad():
            for i, x in enumerate(a['states']):
                q.sample = i >= first
                _, _, hidden, _ = q.step(torch.tensor(x[None]), hidden); forwards += 1
                tape = q.tape[-1]; noise = oracle.normal(size=(1,2))[0] if q.sample else np.zeros(2)
                assert np.array_equal(tape['innovations'], noise)
                if q.sample:
                    mu=tape['locations']; raw=tape['raw_actions']; atom=tape['atom']; sigma=np.asarray(p['raw_sigma'])
                    value=sum(log_ndtr((mu[d]-edge)/sigma[d]) if atom[d]==1 else log_ndtr((-edge-mu[d])/sigma[d]) if atom[d]==-1 else -.5*((raw[d]-mu[d])/sigma[d])**2-math.log(sigma[d])-.5*math.log(2*math.pi) for d in range(2))
                    assert abs(value-float(tape['logp'])) < 1e-10
        slope = fixed = 0; n = len(fixture['states'])
        for key, value in fixture.items():
            if key == 'next_states': fixed += value[0].nbytes
            elif value.ndim and len(value) == n: slope += value[0].nbytes
            elif key in ['history_poses','history_goals','history_times'] and value.ndim and len(value)==n+1:
                slope += value[0].nbytes; fixed += value[0].nbytes
            else: fixed += value.nbytes
        assert slope <= 1536 and fixed <= 8192, (slope, fixed)
        max_slope=max(max_slope,slope)
    repeated=[copy.deepcopy(j) for j in jobs for _ in range(2)]
    seeds=[[20261127750, i, peer] for i in range(3) for peer in range(2)]
    p['panels'] = dict(pilot3=dict(jobs=repeated, exact_jobs=copy.deepcopy(repeated), common_seeds=seeds, baseline_rows=controls))
    def bound(j):
        raw=1536*((j['case']['step_cap']+99)//100)+8192
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={j['id']:bound(j) for j in jobs}
    p['fresh_bytes']=p['full_bytes']=max(p['job_file_bounds'].values())
    raw=sum(bound(j) for j in repeated+repeated)
    assert raw+12*2**20 < p['max_bytes']
    outside=C.outside_bytes(); assert outside+p['max_bytes']+p['margin_bytes'] < p['admission_bytes']
    # Actual fresh worker loads the new forced-prefix job/seed, then cancels before physics.
    folder=C.OUT/'worker_preflight'; folder.mkdir(); wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn'); counts=ctx.RawArray('q',8); left,right=ctx.Pipe()
    child=ctx.Process(target=RN.worker,args=(right,0,wp,counts)); child.start(); right.close()
    try:
        assert left.poll(30); assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        left.send(dict(model=model['path'],job=jobs[0],seed=seeds[0],query=False,cancel_probe=True))
        assert left.poll(30); assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None); child.join(10); assert child.exitcode==0
    finally:
        if child.is_alive(): child.terminate(); child.join(5)
        left.close()
    test=C.OUT/'helper_preflight'; test.mkdir(); (C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5)); C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t750-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19',
        '--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',
        f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    v=subprocess.run(cmd,capture_output=True,text=True,timeout=15); assert v.returncode==0,v.stderr
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',dict(rows=controls,input_files=sorted(files),model=model,baseline_not_repeated=True))
    budget=dict(state='NEW_FROZEN_SAMPLING_QUALIFICATION',physics=sum(j['case']['step_cap'] for j in repeated+repeated),
        commands=29,command_cap=32,science_seconds=1000,audit_seconds=300,main_seconds=450,audit_child_seconds=150,
        prepare_reserved_once=300,close_seconds=60,final_seconds=90,worst_seconds=1050,raw_upper=raw,
        structural_upper=raw+12*2**20,own_bytes=p['max_bytes'],admission_bytes=p['admission_bytes'],outside_bytes=outside,
        margin_bytes=p['margin_bytes'],raw_per_decision_max_seen=max_slope,Actor=0,Value=0,optimizer=0,new_RL=0)
    C.save(C.DOC/'BUDGET_PROPOSAL.json',budget); C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',management_commands=3,all3_actual_prefix_owncarry_fixture=True,
        fixed_sampling_rng_clipped_tail_density_against_stdlib=True,corrupt_prefix_carry_reward_rejected=True,
        actual_worker_cancel_and_helper=True,policy_forward_steps=forwards,native=0,optimizer=0,elapsed_seconds=time.time()-start))
    print('T750_ZERO_UPDATE_PREFLIGHT_PASS',json.dumps(budget),flush=True)


if __name__=='__main__':
    try: main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE_002.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True)); raise

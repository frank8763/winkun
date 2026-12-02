"""Rebuild locked C/F/S once and inspect saved histories; no simulator calls."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / 'stage/docs/closeout_20261202/cfs_qualification'
OUT = ROOT / 'stage/runs/t792_cfs_saved_history_qualification'
HERE = ROOT / 'stage/experiments/t792_paired_noise'
READS = set()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def file_guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    if not path.is_relative_to(ROOT / 'stage/runs'):
        return
    if 'dev_task6_00' in str(path) or 'dev_task6_23' in str(path):
        raise AssertionError('Sealed task access forbidden')
    flags = args[2]
    writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    if writing:
        assert path.is_relative_to(OUT), ('Historical output write forbidden', str(path))
    elif not path.is_relative_to(OUT):
        READS.add(path)


def main(mode):
    begin = time.monotonic()
    sys.addaudithook(file_guard)
    sys.path.insert(0, str(HERE))
    import constrained_ppo_preflight as Q
    E = Q.engine
    logic = E.original.R.load_logic()
    L, torch, np = logic.L, logic.L.torch, logic.np
    E.affinity(14)
    E.runner.confirm_threads()
    def forbidden(*args, **kwargs):
        raise AssertionError('Zero-physics qualification cannot start native')
    logic.Native.start = forbidden
    if mode == 'cold':
        files = sorted({str(Path(m.__file__).resolve().relative_to(ROOT))
                        for m in list(sys.modules.values())
                        if getattr(m, '__file__', None) and Path(m.__file__).resolve().is_relative_to(ROOT)
                        and str(m.__file__).endswith('.py') and Path(m.__file__).is_file()})
        save(DOC/'COLD_IMPORT.json', dict(state='PASS', source_sha256={n:sha(ROOT/n) for n in files},
              elapsed_s=time.monotonic()-begin, model_loads=0, optimizer=0, native=0))
        return
    auth = json.loads((DOC/'AUTHORIZATION.json').read_text())
    stop = float(os.environ['STAGE_PRECHECK_STOP'])
    assert time.time() < stop and mode in ('main', 'audit', 'frozen')
    for name, expected in json.loads((DOC/'SOURCE_LOCK_V3.json').read_text()).items():
        assert sha(ROOT/name) == expected, name
    pid = os.getpid()
    save(DOC/f'{mode}_identity_{pid}.json', dict(pid=pid,
        startticks=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19],
        cgroup=Path('/proc/self/cgroup').read_text(),cpus=sorted(os.sched_getaffinity(0))))
    calls = []
    original_step = torch.optim.Adam.step
    def counted_step(opt, *args, **kwargs):
        assert mode != 'frozen' and time.time() < stop and len(calls) < 8
        E.runner.confirm_threads()
        calls.append(len(calls)+1)
        save(OUT/f'{mode}_adam_{len(calls)}.json', dict(step=len(calls),epoch=time.time()))
        return original_step(opt, *args, **kwargs)
    torch.optim.Adam.step = counted_step
    chain = E.E.load_start(logic)
    _, behavior, value, _, _ = chain
    case = next(c for c in Q.single.CASES if c[0]=='fixed')
    weighted, groups, _, _ = Q.single.load_batch(logic,case,behavior,value)
    reports={}; chains={}; actors={}
    if mode=='frozen':
        for arm in ('C','F','S'):
            saved=torch.load(OUT/f'{arm}.pt',map_location='cpu',weights_only=False)
            actors[arm]=E.as_actor(L,saved['adapters'])
    else:
        replay = E.E.check.replay_features(logic,behavior)
        label = E.panel.margin.branch_label(logic,behavior,'seed3')
        distances=[]
        reports['C']=Q.train(logic,'C',chain,replay,groups,label,distances,mode=='audit',stop)
        chains={'C':chain}
        chains['S']=E.E.load_start(logic)
        reports['S']=Q.train(logic,'S',chains['S'],replay,groups,label,distances,mode=='audit',stop)
        reference=E.E.load_start(logic)[1]
        final,_,rule=Q.joint.solve(logic,weighted,reference,groups,label,replay[0],mode=='audit',return_policies=True)
        reports['F']=dict(policy_sha256=final.phash(),correction=rule)
        actors={'C':chain[1],'F':final,'S':chains['S'][1]}
    lock=json.loads((ROOT/'stage/docs/day_20261201/t792/CONSTRAINED_PPO_NEXT_LOCK.json').read_text())
    candidates={}
    for arm,actor in actors.items():
        assert actor.phash()==lock['policies'][arm]['expected_policy_sha256'],arm
        path=OUT/f'{arm}.pt'
        if mode=='frozen':
            payload=torch.load(path,map_location='cpu',weights_only=False)
        else:
            payload=L.checkpoint(chains[arm][1:]) if arm!='F' else dict(adapters=L.adapters(actor),policy_hash=actor.phash())
        if mode=='main':
            with path.open('xb') as stream:
                torch.save(payload,stream)
        loaded=torch.load(path,map_location='cpu',weights_only=False)
        assert L.M.digest(loaded)==L.M.digest(payload)
        candidates[arm]=dict(policy_sha256=actor.phash(),state_sha256=L.M.digest(payload),
                             file_sha256=sha(path),bytes=path.stat().st_size)
    raw_report=json.loads((ROOT/'stage/docs/day_20261201/t792/fixed_batch_gate/RESULTS.json').read_text())['result']
    inventory=Q.single.checked_inventory(ROOT/'stage/docs/day_20261201/t792/fixed_batch_gate',ROOT/'stage/runs/t792_fixed_batch_gate')
    arrays={}; histories={}
    def commands(actor,record):
        h=None; values=[]
        with torch.no_grad():
            for i,state in enumerate(record['states']):
                assert time.time()<stop
                if i%32==0: E.runner.confirm_threads()
                n=actor.normalized(torch.from_numpy(state[None]))
                encoded,h=actor.core(actor.encoder(n)[None],h)
                values.append(actor.location(encoded[0],n)[0].clamp(-1,1).float().numpy())
        return np.stack(values)
    for i,task in enumerate(lock['evaluations']):
        row=next(r for r in raw_report['rows'] if r['task']==task and r['stage'].startswith('W'))
        path=E.P.checked(inventory[row['record']])
        record=E.panel.restore_record(logic,logic.load(path))
        logic.record_audit.structure(record,autonomous_task=task,
                                     step_cap=lock['task_inputs'][task]['step_cap'])
        logic.record_audit.causal(record,weighted,torch,autonomous=True)
        assert record['task'].item()==task and not record['stochastic'].any()
        baseline=commands(weighted,record)
        assert logic.same(baseline,record['actions'])
        summary={}
        for arm,actor in actors.items():
            value=commands(actor,record)
            arrays[f'{arm}_{i}']=value
            diff=value.astype('f8')-baseline.astype('f8')
            channels={}
            for j,name in enumerate(('drive','steer')):
                indices=np.flatnonzero(value[:,j]!=baseline[:,j])
                channels[name]=dict(changed=int(len(indices)),first_decision=None if not len(indices) else int(indices[0]),
                    rms=float(np.sqrt(np.mean(diff[:,j]**2))),max_abs=float(np.abs(diff[:,j]).max()))
            summary[arm]=dict(channels=channels,entire_command_history_identical=logic.same(value,baseline),
                              commands_sha256=hashlib.sha256(value.tobytes()).hexdigest())
        histories[task]=dict(source_record=row['record'],source_sha256=sha(path),decisions=len(baseline),
                            source_safe=row['safe'],candidates=summary)
    assert len(calls)==(0 if mode=='frozen' else 8)
    if mode in ('main','frozen'):
        with (OUT/'commands.npz').open('xb') as stream: np.savez_compressed(stream,**arrays)
    else:
        with np.load(OUT/'commands.npz',allow_pickle=False) as saved:
            assert set(saved.files)==set(arrays)
            assert all(logic.same(saved[k],v) for k,v in arrays.items())
    core=dict(candidates=candidates,reports=reports,histories=histories,actor_adam_steps=len(calls),
              value_adam_steps=0,native=0,physics=0,
              input_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(READS) if p.is_file()})
    if mode=='audit':
        prior=json.loads((OUT/'frozen.json').read_text())['core']
        assert core['candidates']==prior['candidates'] and core['histories']==prior['histories']
        original=json.loads((ROOT/'stage/docs/day_20261201/t792/CONSTRAINED_PPO_FIXED_PREFLIGHT.json').read_text())['main']['policies']
        assert reports['C']==original['C'] and reports['S']==original['S'], 'Original locked update trace differs'
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) < auth['own_bytes']
    save(OUT/f'{mode}.json',dict(state='PASS',core=core,elapsed_s=time.monotonic()-begin))


if __name__=='__main__':
    try:
        main(sys.argv[1])
    except BaseException:
        target=OUT if OUT.exists() else DOC
        target.mkdir(parents=True,exist_ok=True)
        name=f'{sys.argv[1]}_failure_{time.time_ns()}.txt'
        (target/name).write_text(traceback.format_exc())
        raise

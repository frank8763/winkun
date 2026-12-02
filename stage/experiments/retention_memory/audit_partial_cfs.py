"""Independent audit of seven complete records and one administrative censor."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback
import cfs_closed_loop as C

def main():
    begin=time.monotonic();stop=float(os.environ['STAGE_ACTION_STOP'])
    sys.addaudithook(C.guard_files)
    sys.path.insert(0,str(C.ROOT/'stage/experiments/t792_paired_noise'))
    import constrained_ppo_preflight as Q
    E=Q.engine;logic=E.original.R.load_logic();L=logic.L;np=logic.np
    E.affinity(14);C.Resources.require_available();E.runner.confirm_threads()
    def forbidden(*a,**k):raise AssertionError('Independent partial audit: no native or optimizer')
    logic.Native.start=L.torch.Tensor.backward=L.torch.optim.Adam.step=forbidden
    for path,h in C.read(C.DOC/'SOURCE_LOCK.json').items():assert C.sha(C.ROOT/path)==h,path
    assert C.sha(Path(__file__))==C.read(C.DOC/'PARTIAL_AUDIT_LOCK.json')['sha256']
    expected=C.read(C.PRIOR/'frozen.json')['core']['candidates'];actors={}
    for arm in C.ARMS:
        p=C.PRIOR/f'{arm}.pt';state=L.torch.load(p,map_location='cpu',weights_only=False)
        assert C.sha(p)==expected[arm]['file_sha256'] and L.M.digest(state)==expected[arm]['state_sha256']
        q=L.make_actor().requires_grad_(False);L.set_adapters(q,state['adapters']);assert q.phash()==expected[arm]['policy_sha256'];actors[arm]=q
    contract=C.read(C.DOC/'INPUT_CONTRACT.json');rows=[]
    for i in range(7):
        assert time.time()<stop;C.Resources.require_available()
        arm=C.ARMS[i//4];task=C.TASKS[i%4];job=contract['tasks'][task]['job']
        row=E.panel.read_episode(logic,actors[arm],C.OUT/f'episode_{i:02d}.npz',task,job,record_slot=C.SLOTS[job['case']['step_cap']])
        row.update(arm=arm,policy_sha256=actors[arm].phash())
        assert row==C.read(C.OUT/f'progress_{i+1:02d}.json')['row'];rows.append(row)
    assert len(list(C.OUT.glob('episode_*.npz')))==7
    path=C.OUT/'partial_07.npz';record=E.panel.restore_record(logic,logic.load(path));task=C.TASKS[3]
    partial=logic.record_audit.structure(record,allow_partial=True,autonomous_task=task,step_cap=34697)
    assert partial['state']=='PARTIAL_PRESERVED'
    assert record['policy'].item()==actors['F'].phash() and not record['ownership'].any() and not record['stochastic'].any()
    job=contract['tasks'][task]['job'];initial=job['initial_contract']
    assert C.sha(path)==hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashlib.sha256(record['states'][0].tobytes()).hexdigest()==initial['initial120_sha256']
    assert hashlib.sha256(record['initial'].tobytes()).hexdigest()==initial['integration_sha256']
    assert record['scene'].item()==initial['scene_sha256'] and logic.same(record['goal'],np.array(initial['goal_xy']))
    # Recompute every committed decision; an in-progress hold can have advanced
    # the live recurrent state beyond these rows, so do not assert its last carry.
    q=actors['F'];q.reset_noise();q.sample=False;q.rng=None;h=None
    with L.torch.no_grad():
        for i,x in enumerate(record['states']):
            assert time.time()<stop
            before=np.zeros(64) if h is None else h[0,0].numpy()
            assert logic.same(before,record['hidden_before'][i])
            command,_,h,_=q.step(L.torch.from_numpy(x[None]),h)
            assert logic.same(command[0].numpy(),record['actions'][i])
            for key in ('innovations','raw_actions','atom','locations','logp','stochastic'):
                assert logic.same(np.asarray(q.tape[-1][key]),np.asarray(record[key][i]))
    committed=int(record['native_counts'].sum());charged=int(record['steps_charged'])
    elapsed=float(record['final_native_integration'][0]-record['initial_native_integration'][0])
    assert committed<=charged<=committed+100 and abs(elapsed-.002*charged)<1e-9
    partial.update(raw_sha256=C.sha(path),task=task,arm='F',committed_prefix_decisions=len(record['states']),
                   committed_steps=committed,charged_steps=charged,incomplete_hold_steps=charged-committed,
                   causal_committed_prefix='PASS',terminal_safety='MISSING_ADMINISTRATIVE_CENSOR')
    assert len(list(C.OUT.glob('command_*.json')))==14
    report=dict(state='PASS',scope='Seven complete autonomous records and one administrative censor only',
        rows=rows,partial=partial,complete_native=7,attempted_native=8,unrun_native=4,
        total_physics=sum(r['physics'] for r in rows)+charged,ready_worker_commands=14,
        failed_initialization_attempts=1,total_attempted_commands=15,optimizer=0,
        elapsed_s=time.monotonic()-begin,all_cases_complete=False)
    C.save(C.OUT/'audit.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.OUT/f'audit_failure_{time.time_ns()}.json',dict(traceback=traceback.format_exc()));raise

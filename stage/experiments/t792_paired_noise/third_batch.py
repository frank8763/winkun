"""Precommitted third PPO batch, with independent backward and exact Adam audits."""
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import fixed_batch_gate as B
from third_batch_archive_audit import check_recorded_gradients

P, E, runner, panel, parent = B.P, B.E, B.runner, B.panel, B.Parent
SPEC = panel.BASE/'THIRD_BATCH_LOCK.json'
assert P.sha(SPEC.read_bytes()) == 'a78f301818ad93998d354ffd37cd1583d7a0850fc14d7719c46df79b2c63937a'
spec = P.read(SPEC)
ARCHIVE = B.OUT
DOC = B.DOC = runner.DOC = panel.DOC = parent.DOC = P.DOC = panel.BASE/'third_batch'
OUT = B.OUT = runner.OUT = panel.OUT = parent.OUT = P.RUNS/'t792_third_batch'
ENTRY = B.ENTRY = runner.ENTRY = Path(__file__).resolve()
B.TRAIN = tuple(tuple(x) for x in spec['training_rollouts_in_order'])
budget = spec['budget']['all']
panel.OWN, panel.ADMISSION = budget['own_bytes'], spec['budget']['base_admission_bytes'] + 34*2**20
PREFIX = 'stage-day-t792-third-batch'
B.UNITS = runner.UNITS = {k:f'{PREFIX}-{k}.service' for k in B.LIMITS}
B.SUPERVISOR = runner.SUPERVISOR = f'{PREFIX}-supervisor.service'
runner.POST_LIMITS_BY_NATIVE = {5:dict(audit=30,sync=45)}
runner.PATHS = [x.relative_to(P.ROOT) for x in (ENTRY,DOC)]


def update(logic, chain, replay, groups, clock, folder, producer):
    L, torch, np = logic.L, logic.L.torch, logic.np
    parent_state, actor, value, adam, value_adam = chain
    variables = L.M.L.variables(actor)
    names = {id(v):name for name,v in actor.named_parameters()}
    order = [names[id(v)] for v in variables]
    captured = [[] for _ in variables]
    masks = []

    class ActorClock:
        def time(self):
            now = clock.time()
            with torch.no_grad():
                flags = []
                for features, raw, old_density, _, advantage in groups:
                    ratio = (L.density(L.M.location(actor,features),raw)-old_density).exp()
                    scaled = ratio*advantage
                    clipped = ratio.clamp(.8,1.2)*advantage
                    flags.extend((ratio < .8, ratio > 1.2, scaled < clipped, scaled == clipped))
                masks.append(L.M.digest(flags))
            return now

    replay_actor, replay_adam = copy.deepcopy((actor,adam)) if not producer else (None,None)
    first = B.first_adam_step(L,actor,groups,replay,parent_state)
    hooks = [v.register_hook(lambda g, c=c: c.append(g.detach().clone())) for v,c in zip(variables,captured,strict=True)]
    try:
        actor_trace = E.update_actor(L,actor,adam,groups,replay,'W',first,ActorClock())
    finally:
        for hook in hooks:
            hook.remove()
    preclip = np.stack([np.concatenate([g.numpy().ravel() for g in grads]) for grads in zip(*captured,strict=True)])
    assert preclip.dtype == np.float64 and preclip.shape == (4,11906) and np.isfinite(preclip).all()
    trace = dict(actor=actor_trace,value=E.update_value(L,value,value_adam,groups,clock),
                 advantages=L.M.digest([g[-1] for g in groups]),parameters=order,masks=masks)
    path = folder/'preclip.npy'
    trace_path = folder/'UPDATE_TRACE.json'
    w_path = folder/'after_W.pt'
    if producer:
        with path.open('xb') as file:
            np.save(file,preclip,allow_pickle=False)
        trace['preclip_sha256'] = P.sha(path.read_bytes())
        P.save(trace_path,trace)
        assert path.stat().st_size + trace_path.stat().st_size < 524288
        with w_path.open('xb') as file:
            torch.save(L.checkpoint(chain[1:]),file)
        assert w_path.stat().st_size <= 640*1024
    saved = P.read(trace_path)
    assert P.sha(path.read_bytes()) == saved['preclip_sha256']
    stored = torch.load(w_path,map_location='cpu',weights_only=False)
    assert stored['base']==parent_state['base']
    for part, key in [('actor','adapters'),('value','value')]:
        assert L.M.digest(stored[key]) == saved[part][-1]['parameters_sha256']
        assert L.M.digest(stored[part+'_opt']) == saved[part][-1]['optimizer_sha256']
    policy = L.make_actor()
    L.set_adapters(policy,stored['adapters'])
    assert policy.phash()==stored['policy_hash']
    evidence = None
    if not producer:
        assert all(trace[k]==saved[k] for k in ('advantages','parameters','masks','value'))
        original = np.load(path,allow_pickle=False)
        assert original.shape==preclip.shape and original.dtype==preclip.dtype and np.isfinite(original).all()
        errors = np.abs(original-preclip).max(axis=1)
        assert np.all(errors<=1e-12*np.maximum(1,np.abs(original).max(axis=1)))
        assert [r['norm']>1 for r in actor_trace]==[r['norm']>1 for r in saved['actor']]
        split = np.split(original,np.cumsum([v.numel() for v in variables])[:-1],axis=1)
        grad_tensors = [[torch.from_numpy(g.reshape(v.shape).copy()) for g in col] for col,v in zip(split,variables,strict=True)]
        check_recorded_gradients(L,replay_actor,replay_adam,grad_tensors,saved['actor'])
        evidence = dict(actor_bitwise=actor_trace==saved['actor'], gradient_max_abs_by_step=errors.tolist(),
                        value_bitwise=True, ppo_masks_exact=True, recorded_gradient_adam_exact=True)
    return policy, dict(file_sha256=P.sha(w_path.read_bytes()),state_sha256=L.M.digest(stored)), evidence


def run_batch(logic,jobs,chain,replay,end,main):
    L=logic.L
    behavior=L.make_actor()
    L.set_adapters(behavior,chain[0]['adapters'])
    clock=B.Clock(end-170 if main else end)
    checked,rows=[],[]
    def episode(task,actor,phase,seed=None,recalc=None):
        job=jobs['tasks'][task]['job']
        clock.time()
        slot=B.SLOTS[job['case']['step_cap']]
        if task not in checked:
            if main:
                assert panel.collect(logic,actor,task,job,0,clock.end,cancel=True,check_resources=runner.confirm_threads,
                                     policy_seed=seed)=='ZERO_STEP_PASS'
            checked.append(task)
        i=len(rows)
        path=OUT/f'episode_{i:02d}.npz'
        if main:
            with L.torch.no_grad():
                panel.collect(logic,actor,task,job,i,clock.end,policy_seed=seed,
                              check_resources=runner.confirm_threads,record_slot=slot)
        row=panel.read_episode(logic,actor,path,task,job,policy_seed=seed,record_slot=slot)
        if not main and recalc is not None:
            record=logic.load(path)
            states=record['states']
            noise=L.torch.zeros((len(states),2),dtype=L.torch.float64)
            act=panel.margin.projection.single_row_commands(logic,recalc,states,noise)
            assert logic.same(act.numpy(),record['actions'])
        rows.append(dict(row,stage=phase,seed=seed,record=path.name))
        return rows[-1]

    shared=[episode(task,behavior,'shared',seed) for task,seed in B.TRAIN]
    records=[panel.restore_record(logic,logic.load(OUT/r['record'])) for r in shared]
    groups=E.common_batch(L,chain[1],chain[2],records,shared)
    w,w_meta,audit=update(logic,chain,replay,groups,clock,OUT,main)
    w.requires_grad_(False)
    w_test=chain[1].requires_grad_(False)
    old=B.OLD
    first=episode(old[0],w,'W_old',recalc=w_test)
    status='W_NO_FORGETTING_SIGNAL'
    d_meta=rule=exact=None
    w_new=[]; d_rows=[]
    if not first['safe']:
        clock.end=end
        repeated=episode(old[0],w,'W_first_loss_exact',recalc=w_test)
        exact=first['raw_sha256']==repeated['raw_sha256']
        status='W_REPEAT_NOT_EXACT'
        if exact:
            guard=episode(old[1],w,'W_old',recalc=w_test)
            status='W_OTHER_OLD_LOST'
            if guard['safe']:
                for task in B.NEW:
                    r=episode(task,w,'W_new',recalc=w_test)
                    w_new.append(r)
                    if not r['safe']:
                        break
                status='W_NEW_GATE_FAILED'
                if len(w_new)==2 and all(r['safe'] for r in w_new):
                    d,rule=B.make_d(logic,behavior,w)
                    status='D_NO_EFFECTIVE_TREATMENT'
                    d_test=None
                    if not main:
                        d_test,reconstructed=B.make_d(logic,behavior,w_test)
                        assert reconstructed['state']==rule['state'] and (d_test is None)==(d is None)
                    if d is not None:
                        d_meta=B.model_checkpoint(logic,'D_prime.pt',dict(policy=d.phash(),adapters=L.adapters(d)),128*1024,main)
                        d_rows=[episode(task,d,'D_panel',recalc=d_test) for task in old+B.NEW]
                        status='D_PANEL_COMPLETE'
    losses=[r['task'] for r in rows if r['stage']=='W_old' and not r['safe']]
    d_losses=[r['task'] for r in d_rows[:2] if not r['safe']] if d_rows else None
    total=sum(r['physics'] for r in rows)
    assert total<=budget['physics'] and len(rows)<=13 and len(rows)+len(checked)+2<=21
    assert len(list(OUT.glob('episode_*.npz')))==len(rows)
    if not main:
        P.save(OUT/'audit_detail.json',dict(audit, archived_execution_checked=True,
               status='BITWISE' if audit['actor_bitwise'] else 'ROUNDOFF_CONSISTENT_ACTOR_NOT_BITWISE'))
    return dict(state=status,rows=rows,native=len(rows),physics=total,commands=len(rows)+len(checked)+2,
                w_lost=losses,w_first_loss_exact=exact,w_new_safe=sum(r['safe'] for r in w_new) if len(w_new)==2 else None,
                d_lost=d_losses,d_new_safe=sum(r['safe'] for r in d_rows[2:]) if d_rows else None,
                fewer_lost=len(losses)-len(d_losses) if d_rows else None, d_rule=rule,
                w_checkpoint=w_meta,d_checkpoint=d_meta,optimizer=dict(actor=4,value=16),heldout_used=False)


def cold(mode,folder):
    logic=B.R.load_logic()
    jobs,chain,replay,_=B.inputs(logic)
    rows=P.read(ARCHIVE/'main.json')['rows'][:4]
    data=[]
    for row in rows:
        job=jobs['tasks'][row['task']]['job']
        path=ARCHIVE/row['record']
        assert P.sha(path.read_bytes())==row['raw_sha256']
        data.append(panel.restore_record(logic,logic.load(path)))
    groups=E.common_batch(logic.L,chain[1],chain[2],data,rows)
    _,_,audit=update(logic,chain,replay,groups,B.Clock(time.time()+40),folder,mode=='cold-produce')
    if audit is not None:
        print(audit,flush=True)


def launch():
    with (DOC/'launch.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not OUT.exists() and not (DOC/'AUTHORIZATION.json').exists()
        parent.exited([B.SUPERVISOR,*B.UNITS.values()])
        assert P.read(DOC/'COLD_START.json')['wall_s']<45
        start=time.monotonic()
        while time.monotonic()-start<30:
            parent.Resources.require_available()
            time.sleep(.4)
        P.save(DOC/'PRE_WINDOW_ISOLATION.json',dict(seconds=time.monotonic()-start,**parent.Resources.require_available()))
        stop=time.time()+600
        auth=dict(outer_stop=stop,units=B.UNITS,supervisor=B.SUPERVISOR,own_bytes=panel.OWN,train=B.TRAIN,
                  holds=B.LIMITS,protocol_sha256=P.sha(SPEC.read_bytes()),approved_delta_mib=34,
                  admission_bytes=panel.ADMISSION,hard_bytes=panel.HARD,storage=panel.storage(),budget=budget)
        P.save(DOC/'AUTHORIZATION.json',auth)
        P.save(DOC/'REGISTERED_UNITS.json',dict(units=B.UNITS,supervisor=B.SUPERVISOR))
        P.save(DOC/'INPUT_CONTRACT.json',E.verified_contract())
        P.save(DOC/'SOURCE_LOCK.json',panel.source_lock())
        head=parent.publish('Register third PPO batch and conditional frozen panel',runner.PATHS)
        P.save(DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
        assert time.time()+sum(B.LIMITS.values())+20<stop
        parent.Resources.require_available()
        parent.start(B.SUPERVISOR,stop-time.time(),'15','15','384M',['/usr/bin/python3',str(ENTRY),'supervise'],'supervisor')


if __name__=='__main__':
    mode=sys.argv[1]
    B.run_batch=run_batch
    if mode in ('cold-produce','cold-audit'):
        cold(mode,Path(sys.argv[2]))
    elif mode in ('main','audit'):
        B.scientific(mode)
    else:
        {'launch':launch,'preflight':B.preflight,'supervise':runner.supervise,'transport':runner.transport}[mode]()

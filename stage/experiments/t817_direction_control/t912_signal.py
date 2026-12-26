"""Offline, pre-optimizer derivatives at the archived common T786 starting point."""
import sys, os, fcntl, time, traceback
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import t905_panel as t
from t905_panel import base, fixed, leases, read, write
here=Path(__file__).resolve()
proto=base.DOC/'T912_SIGNAL_PROTOCOL.md'
auth=base.DOC/'T912_SIGNAL_AUTHORIZATION.json'
out=fixed.RUNS/'t912_signal'
old=fixed.RUNS/'memory_weighted_fork/safety_ppo_pinned_worker_recovery'
plan=base.DOC.parent/'memory_weighted_fork'/old.name/'AUTHORIZATION.json'
update=old/'commits/batch_1/safety/UPDATE.json'
receipt=old/'LOCAL_READBACK.json'
assert __debug__
start=time.monotonic()
last=0.
def guard(force=False):
    global last
    assert os.sched_getaffinity(0)=={14} and time.monotonic()-start<180
    if force or time.monotonic()-last>.25:
        while 14 not in leases.resource_sample()[0]:
            assert time.monotonic()-start<175
            time.sleep(.5)
        last=time.monotonic()

def register():
    assert not out.exists() and not auth.exists()
    members={m['path']:m['sha256'] for m in read(receipt)['members']}
    assert fixed.sha(plan)==members[base.pin(plan)]=='a149b86e2718d0ba26f48ae892bd447e4cde85801a188a7bbfe05567b4087b64'
    jobs=read(plan)['train'][0]
    assert len(jobs)==4 and all(j['id'].startswith('train_1_') and j['prefix']==0 for j in jobs)
    paths=[plan,update]+[old/'safety'/j['id']/name for j in jobs for name in ['physics.npz','commands.npz','episode.npz','ATTEMPT.json','ACCOUNT.json']]
    pins={base.pin(p):members[base.pin(p)] for p in paths}
    for p in [receipt,here,proto]+[here.with_name(n+'.py') for n in ['safety_ppo_paired_pilot','safety_ppo_zero_physics_preflight','memory_weighted_t786_prefix_ppo','memory_weighted_t786_prefix_ppo_recovery']]:
        pins[base.pin(p)]=fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    guard(True)
    write(auth,dict(inputs=pins,train=jobs,physics=0,optimizer=0,passes=['main','cold'],budget=0.,seconds_per_role=180))
    out.mkdir()

def gradients(role):
    import safety_ppo_paired_pilot as pilot
    import torch
    with ExitStack() as stack:
        env=pilot.prepare_logic(stack,14,'offline')
        prior,_,kernel,_,learner,_,_=env
        cfg=pilot.config()
        assert cfg['train'][0]==read(auth)['train']
        guard(True)
        obj,locked,rows,groups,initial=pilot.prepare_batch(env,cfg,old,'safety',1,guard)
        pilot.validate_batch(rows)
        record=read(update)
        actor,value,ao,vo=obj
        assert actor.phash()==record['before'] and initial==record['lambda_before']==0.
        params=[p for p in actor.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params)==11906
        costs=[r['cost'] for r in rows]
        assert costs==record['costs'] and kernel.batch_multiplier(costs,initial,.5)==(.25,0.)
        weight=max(0.,initial+.5*(sum(costs)/len(costs)-read(auth)['budget']))
        assert weight==.125
        rewards=[]; penalties=[]; errors=[]
        for row,group in zip(rows,groups,strict=True):
            guard()
            oldlp=learner.density(group['loc'],group['raw']).detach()
            lp=learner.density(learner.M.location(actor,group),group['raw'])
            ratio=(lp-oldlp).exp()
            errors.append(float((ratio.detach()-1).abs().max()))
            advantage={'arrival':1.,'timeout':0.,'collision':-1.}[row['outcome']]-value(group['f']).detach()
            if role=='main':
                clip=ratio.clamp(.8,1.2)
                rewards.append(-torch.minimum(ratio*advantage,clip*advantage).sum()/512)
                penalties.append(kernel.cost_surrogate(torch,ratio,clip,row['cost']))
            else:
                assert row['raw_terminal_flags'][0]==row['raw_terminal_flags'][3]==row['cost']
                rewards.append(-(lp*advantage).sum()/512)
                penalties.append(lp.sum()*row['raw_terminal_flags'][3]/lp.numel())
        assert max(errors)<1e-10
        def grad(terms,retain):
            xs=torch.autograd.grad(torch.stack(terms).mean(),params,retain_graph=retain)
            return torch.cat([x.reshape(-1) for x in xs]).detach().numpy()
        g,h=grad(rewards,True),grad(penalties,False)
        assert not ao.state and not vo.state and actor.phash()==record['before'] and learner.M.L.fixed_hash(actor)==locked
        norm=np.linalg.norm
        def cosine(x,y):return float(np.dot(x,y)/norm(x)/norm(y))
        assert np.isfinite([g,h]).all() and norm(h)>0 and abs(norm(g)-record['actor_losses_and_gradient_norms'][0][1])<1e-9
        z=g+weight*h
        result=dict(role=role,costs=costs,holds=[r['autonomous_holds'] for r in rows],actor=actor.phash(),old_lambda=0.,diagnostic_lambda=weight,
                    g=float(norm(g)),h=float(norm(h)),combined=float(norm(z)),relative=float(weight*norm(h)/norm(g)),cos_gh=cosine(g,h),
                    angle_deg=float(np.degrees(np.arccos(np.clip(cosine(g,z),-1,1)))),ratio_error=max(errors),optimizer=0,physics=0)
        guard(True)
        if role=='cold':
            original=np.load(out/'main.npy',allow_pickle=False)
            result['max_abs_error']=float(np.max(np.abs(original-np.stack([g,h]))))
            assert result['max_abs_error']<1e-9
            result['state']='COLD_PASS'
        with (out/(role+'.npy')).open('xb') as f:np.save(f,np.stack([g,h]),allow_pickle=False)
        write(out/(role+'.json'),result)
        print(result)
        if role=='cold':
            assert sum(p.stat().st_size for p in out.iterdir())<2**21-16384
            t.receipt([auth,proto,here,*sorted(out.iterdir())],out/'LOCAL_READBACK.json')

if __name__=='__main__':
    role=sys.argv[1]
    assert role in ('register','main','cold')
    guard(True)
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if role=='register':register()
        else:
            leases.verify_inputs(read(auth))
            if role=='cold':assert (out/'main.json').is_file()
            write(out/(role+'_START.json'),dict(pid=os.getpid(),ticks=Path('/proc/self/stat').read_text().split()[21],auth=fixed.sha(auth)))
            try:gradients(role)
            except BaseException:
                write(out/(role+'_FAILED.json'),dict(error=traceback.format_exc()))
                raise

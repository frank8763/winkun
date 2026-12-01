"""Independent causal-command audit of preserved partial records; no native steps."""
from pathlib import Path
import os
import sys
import time
import numpy as np
import contract as P

DOC=P.DOC/'partial_review'
OUT=P.RUNS/'t792_paired_noise_partial_audit'
UNIT='stage-day-t792-partial-audit.service'
sys.path.insert(0,str(P.HERE.parent/'t786_ppo_retention_baseline'))
import t786_learner as L
sys.path.insert(0,str(P.HERE.parent/'night_20261130_1201'))
import stage1130_resources as Resources


def same(a,b):
    return (a.shape,a.dtype,a.tobytes())==(b.shape,b.dtype,b.tobytes())


def main():
    assert UNIT in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end=float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    a=P.read(DOC/'AUTHORIZATION.json');s=P.inputs()
    assert a['unit']==UNIT and a['audit_budget_s']==20
    assert not OUT.exists();OUT.mkdir()
    def forbidden(*args,**kwargs):raise RuntimeError('Partial audit forbids learning')
    L.torch.Tensor.backward=L.torch.autograd.grad=L.torch.optim.Adam.step=forbidden
    q=L.make_actor();saved=L.torch.load(P.checked(s['candidate']),map_location='cpu',weights_only=False)
    L.set_adapters(q,saved['adapters']);assert q.phash()==saved['policy_hash']
    rows=[]
    with L.torch.no_grad():
        for r in a['partials']:
            path=P.checked(r)
            with np.load(path,allow_pickle=False) as archive:d=dict(archive)
            x,u=d['states'],d['actions'];steps=int(d['steps'])
            assert x.dtype==u.dtype==np.float32 and x.shape==(len(u),120) and u.shape[1:]==(2,)
            assert len(u)==(steps+99)//100 and P.sha(x[0].tobytes())==s['initial_contract']['initial120_sha256']
            assert same(x[1:,117:119],u[:-1])
            assert d['hold_sha256'].shape==(len(u),32) and d['integration'].shape==(203,)
            assert abs(float(d['integration'][0])-steps*.002)<1e-9
            q.reset_noise();q.sample=True;q.rng=np.random.default_rng(r['seed']);h=None
            for i,(obs,executed) in enumerate(zip(x,u,strict=True)):
                assert time.time()<end
                if i%50==0:Resources.require_available()
                command,_,h,_=q.step(L.torch.from_numpy(obs[None]),h)
                assert same(command[0].numpy(),executed),(r['seed'],i)
            rows.append(dict(seed=r['seed'],decisions=len(u),executed_physics=steps,
                 source_sha256=r['sha256'],all_causal_commands_bitwise=True,
                 hold_digest_sha256=P.sha(d['hold_sha256'].tobytes()),
                 final_integration_sha256=P.sha(d['integration'].tobytes()),
                 terminal_flags='MISSING',per_hold_poses='MISSING',physical_boundary_summary='MISSING'))
    report=dict(state='PARTIAL_COMMAND_AUDIT_PASS',rows=rows,source_policy=q.phash(),
        total_actual_native=2,total_actual_physics=sum(r['executed_physics'] for r in rows),
        complete_paired_records=0,lost='NOT_EVALUATED',gained='NOT_EVALUATED',
        independent_native_added=0,optimizer=0,backward=0,heldout_used=False,
        limitation='Causal commands and preserved bytes verified; no invented missing poses, terminal flags, or complete paired verdict.')
    P.save(OUT/'audit.json',report)
    print(report['state'],flush=True)


if __name__=='__main__':main()

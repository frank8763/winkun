"""Disposable paired PPO replay with deployed constraints after each Adam step."""
import argparse
import copy
import io
import json
import os
import time

import final_head_joint_constraints as joint


engine, single = joint.engine, joint.single


def train(logic, arm, chain, replay, groups, label, distances, audit, stop):
    L, torch = logic.L, logic.L.torch
    _,actor,value,adam,value_adam = chain
    parameters = L.M.L.variables(actor)
    fixed = L.M.L.fixed_hash(actor)
    trace = []
    for index in range(4):
        assert time.time() < stop
        engine.runner.confirm_threads()
        prior = engine.as_actor(L,L.adapters(actor))
        adam.zero_grad(set_to_none=True)
        loss = engine.E.actor_objective(L,actor,groups,replay,engine.E.ARMS['W'],initial_step=index == 0)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        gradients = [p.grad.detach().clone() for p in parameters]
        expected,_ = engine.E.check.one_adam_step(torch,parameters,gradients,copy.deepcopy(adam.state_dict()))
        adam.step()
        assert torch.equal(torch.cat([p.detach().flatten() for p in parameters]),expected)
        proposal = engine.as_actor(L,L.adapters(actor))
        proposal_sha = proposal.phash()
        score_before = engine.panel.margin.projection.ppo_objective(L,proposal,groups)
        if arm == 'C':
            before = engine.panel.margin.commands(logic,proposal,label)
            if before['endpoint_reached']:
                final = proposal
                distance = 0.
                correction = dict(state='ALREADY_FEASIBLE',numerical_gate=True,delta_l2=0.)
            else:
                final,_,correction = joint.solve(logic,proposal,prior,groups,label,replay[0],audit,
                                                 return_policies=True)
                assert correction['numerical_gate'],correction
                distance = correction['delta_l2']
            distances.append(distance)
            match_error = 0.
        else:
            distance = distances[index]
            final,match_error = joint.nominal_control(logic,proposal,replay[0],distance)
            correction = dict(state='MATCHED_IMITATION',relative_norm_error=match_error,delta_l2=distance)
        opt_sha = L.M.digest(adam.state_dict())
        L.set_adapters(actor,L.adapters(final))
        assert opt_sha == L.M.digest(adam.state_dict())
        assert L.M.L.fixed_hash(actor) == fixed
        readout = engine.panel.margin.commands(logic,actor,label)
        score_after = engine.panel.margin.projection.ppo_objective(L,actor,groups)
        if arm == 'C':
            assert readout['endpoint_reached'] and score_after >= score_before
        trace.append(dict(step=index+1,loss=float(loss.detach()),raw_gradient_l2=float(norm),
            clipped_gradient_sha256=L.M.digest(gradients),proposal_sha256=proposal_sha,
            corrected_policy_sha256=actor.phash(),adam_sha256=opt_sha,
            proposal_ppo=score_before,corrected_ppo=score_after,command=readout,
            correction=correction,optimizer_moments_unchanged_by_correction=True))
    assert all(int(s['step']) == 20 for s in adam.state.values())
    state = L.checkpoint((actor,value,adam,value_adam))
    buffer = io.BytesIO()
    torch.save(state,buffer)
    assert buffer.tell() <= 640*1024
    return dict(policy_sha256=actor.phash(),trace=trace,checkpoint_bytes=buffer.tell(),
                final_state_sha256=L.M.digest(state),actor_adam_steps=4,value_adam_steps=0)


def main(audit, case_name):
    start = time.monotonic()
    stop = float(os.environ['STAGE_PRECHECK_STOP'])
    engine.parent.Resources.require_available()
    logic = engine.original.R.load_logic()
    engine.affinity(14)
    chain = engine.E.load_start(logic)
    _,behavior,value,_,_ = chain
    case = next(case for case in single.CASES if case[0] == case_name)
    _,groups,checkpoint,rows = single.load_batch(logic,case,behavior,value)
    replay = engine.E.check.replay_features(logic,behavior)
    label = engine.panel.margin.branch_label(logic,behavior,'seed3')
    def forbidden(*args,**kwargs):
        raise AssertionError('Qualification cannot start native')
    logic.Native.start = forbidden
    distances = []
    constrained = train(logic,'C',chain,replay,groups,label,distances,audit,stop)
    matched = train(logic,'S',engine.E.load_start(logic),replay,groups,label,distances,audit,stop)
    assert constrained['trace'][0]['proposal_sha256'] == matched['trace'][0]['proposal_sha256']
    assert constrained['policy_sha256'] != matched['policy_sha256']
    assert time.time() < stop
    print(json.dumps(dict(state='PER_ADAM_CONSTRAINED_PPO_PREFLIGHT',audit=audit,case=case[0],
        archived_W=checkpoint,shared_record_sha256=[row['raw_sha256'] for row in rows],
        policies={'C':constrained,'S':matched},matched_correction_norms=distances,
        actor_adam_steps_discarded=8,value_adam_steps=0,native=0,physics=0,
        persisted_candidates=0,elapsed_s=time.monotonic()-start),indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--case',choices=[case[0] for case in single.CASES],default='fixed')
    args = parser.parse_args()
    main(args.audit,args.case)

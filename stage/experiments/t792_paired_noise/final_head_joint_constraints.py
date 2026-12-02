"""Qualify final steering constraints and the finite clipped-PPO objective."""
import argparse
import json
import os
import time

import final_head_constraint as single


engine = single.engine


def solve(logic, weighted, behavior, groups, label, audit):
    from scipy.optimize import minimize

    L, torch, np = logic.L, logic.L.torch, logic.np
    margin = engine.panel.margin
    q = engine.as_actor(L, L.adapters(weighted))
    q.steer_adapter.requires_grad_(True)
    parameters = tuple(q.steer_adapter.parameters())
    origin = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    full = torch.nn.utils.parameters_to_vector(L.M.L.variables(weighted)).detach()
    reference = torch.nn.utils.parameters_to_vector(L.M.L.variables(behavior)).detach()
    radius = float((full-reference).norm())
    a = margin.action_gradient(L, q, label, parameters)
    p = margin.ppo_gradient(L, q, groups, parameters)
    anorm, pnorm = float(a.norm()), float(p.norm())
    assert min(radius, anorm, pnorm) > 0
    u = a/anorm
    orthogonal = p-(p @ u)*u
    assert float(orthogonal.norm()) > 1e-12*pnorm
    v = orthogonal/orthogonal.norm()
    basis = torch.stack((u,v), dim=1)
    features, _, noise, cut, _, target, direction, width, _ = label
    selected = {key:features[key][cut:cut+1] for key in ('f','logits')}
    score_before = margin.projection.ppo_objective(L,q,groups)
    # One float32 relative unit covers the deployed command's rounding error.
    rounding_guard = float(torch.finfo(torch.float32).eps * direction.abs().sum())
    score_guard = 64*torch.finfo(torch.float64).eps*max(1.,abs(score_before))
    score_scale = max(radius*pnorm,1e-12)
    initial_command = L.M.location(q,selected)[0] + .05*noise[cut]
    deficit = float((target-initial_command.detach()) @ direction) + rounding_guard
    active = bool(a @ p < 0)
    ascent = a-(a @ p)/(p @ p)*p if active else a
    denominator = float(a @ ascent)
    assert denominator > 0
    initial_delta = max(0.,deficit)*ascent/denominator
    if audit:
        a_np,p_np = a.numpy(),p.numpy()
        if active:
            gram = np.array([[a_np @ a_np,a_np @ p_np],[a_np @ p_np,p_np @ p_np]])
            multipliers = np.linalg.solve(gram,np.array([max(0.,deficit),0.]))
            independent = multipliers[0]*a_np + multipliers[1]*p_np
        else:
            independent = max(0.,deficit)*a_np/(a_np @ a_np)
        np.testing.assert_allclose(independent,initial_delta.numpy(),atol=1e-12,rtol=1e-10)
    initial_x = (basis.T @ initial_delta/radius).numpy()
    assert np.linalg.norm(initial_x) < 1., 'Linear feasible point outside locked radius'
    cached = {}

    def constraints(x):
        key = np.asarray(x,dtype=np.float64).tobytes()
        if key in cached:
            return cached[key]
        flat = origin + radius*basis @ torch.from_numpy(np.asarray(x,dtype=np.float64))
        margin.copy_vector(torch,parameters,flat)
        command = (L.M.location(q,selected)[0]+.05*noise[cut]).clamp(-1,1)
        directional = (command-target) @ direction
        command_gradient = torch.cat([g.detach().flatten() for g in
            torch.autograd.grad(directional,parameters)])
        score = margin.projection.ppo_objective(L,q,groups)
        score_gradient = margin.ppo_gradient(L,q,groups,parameters)
        values = np.array([(float(directional)-rounding_guard)/width,
                           (score-score_before-score_guard)/score_scale,1-float(x @ x)])
        jacobian = np.stack(((radius*basis.T @ command_gradient).numpy()/width,
                             (radius*basis.T @ score_gradient).numpy()/score_scale,-2*x))
        cached[key] = values,jacobian
        return values,jacobian

    result = minimize(lambda x:.5*float(x @ x),initial_x,jac=lambda x:x,
        constraints={'type':'ineq','fun':lambda x:constraints(x)[0],
                     'jac':lambda x:constraints(x)[1]},
        method='SLSQP',bounds=((-1.,1.),(-1.,1.)),options={'maxiter':40,'ftol':1e-12})
    margin.copy_vector(torch,parameters,origin+radius*basis @ torch.from_numpy(result.x))
    q.requires_grad_(False)
    final = engine.as_actor(L,L.adapters(q))
    readout = margin.commands(logic,final,label)
    score = margin.projection.ppo_objective(L,final,groups)
    delta = torch.nn.utils.parameters_to_vector(final.steer_adapter.parameters()).detach()-origin
    assert all(logic.same(L.adapters(final)[key].numpy(),value.numpy())
               for key,value in L.adapters(weighted).items() if key.startswith('drive_adapter.'))
    assert L.M.L.fixed_hash(final) == L.M.L.fixed_hash(weighted)
    _,states,innovations,cut,*_ = label
    commands = [margin.projection.single_row_commands(logic,actor,states,innovations).numpy()
                for actor in (weighted,final)]
    assert logic.same(commands[0][:,0],commands[1][:,0])
    changed = int((commands[0][:,1]!=commands[1][:,1]).sum())
    changed_at_label = bool(commands[0][cut,1]!=commands[1][cut,1])
    gate = (bool(result.success) and readout['endpoint_reached'] and changed_at_label
            and score >= score_before and float(delta.norm()) <= radius+1e-12)
    return dict(solver_success=bool(result.success),solver_status=int(result.status),
                solver_message=str(result.message),iterations=int(result.nit),evaluations=len(cached),
                initial_ppo_constraint_active=active,command_ppo_gradient_cosine=float(a @ p/(a.norm()*p.norm())),
                normalized_coordinates=result.x.tolist(),final_command=readout,
                radius=radius,delta_l2=float(delta.norm()),policy_sha256=final.phash(),
                ppo_before=score_before,ppo_after=score,ppo_change=score-score_before,
                drive_parameters_bitwise=True,drive_commands_bitwise=True,backbone_bitwise=True,
                changed_steer=changed,changed_at_label=changed_at_label,
                round_guard=rounding_guard,ppo_round_guard=score_guard,numerical_gate=gate)


def main(audit):
    start = time.monotonic()
    stop = float(os.environ['STAGE_PRECHECK_STOP'])
    engine.parent.Resources.require_available()
    logic = engine.original.R.load_logic()
    engine.affinity(14)
    _,behavior,value,_,_ = engine.E.load_start(logic)
    def forbidden(*args,**kwargs):
        raise AssertionError('Qualification cannot use native or Actor Adam steps')
    logic.Native.start = forbidden
    logic.L.torch.optim.Adam.step = forbidden
    cases = []
    for case in single.CASES:
        assert time.time() < stop
        engine.runner.confirm_threads()
        weighted,groups,checkpoint,rows = single.load_batch(logic,case,behavior,value)
        label = engine.panel.margin.branch_label(logic,behavior,'seed3')
        cases.append(dict(case=case[0],checkpoint=checkpoint,
            shared_record_sha256=[row['raw_sha256'] for row in rows],
            solution=solve(logic,weighted,behavior,groups,label,audit)))
    assert time.time() < stop
    print(json.dumps(dict(state='FINAL_HEAD_JOINT_CONSTRAINT_PREFLIGHT',cases=cases,audit=audit,
        native=0,physics=0,formal_ppo_updates=0,actor_adam_steps=0,persisted_candidates=0,
        elapsed_s=time.monotonic()-start),indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    main(parser.parse_args().audit)

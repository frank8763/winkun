"""Qualify final steering constraints and the finite clipped-PPO objective."""
import argparse
import json
import os
import time

import final_head_constraint as single


engine = single.engine


def minimum_norm_halfplanes(np, jacobian, rhs):
    """Enumerate both single active sets and the two-constraint active set."""
    candidates = [np.zeros(2)]
    for row, bound in zip(jacobian, rhs, strict=True):
        norm_squared = float(row @ row)
        if norm_squared > 1e-24:
            candidates.append(row * bound/norm_squared)
    gram = jacobian @ jacobian.T
    if np.linalg.matrix_rank(gram, tol=1e-14*max(1.,float(np.linalg.norm(gram)))) == 2:
        candidates.append(jacobian.T @ np.linalg.solve(gram,rhs))
    feasible = [x for x in candidates if np.all(jacobian @ x >= rhs-1e-12)]
    if not feasible:
        return None
    return min(feasible,key=lambda x:float(x @ x))


def nominal_control(logic, weighted, nominal, distance):
    L, torch = logic.L, logic.L.torch
    control = engine.as_actor(L,L.adapters(weighted))
    if distance == 0:
        return control,0.
    control.steer_adapter.requires_grad_(True)
    parameters = tuple(control.steer_adapter.parameters())
    origin = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    imitation = (L.M.location(control,nominal).clamp(-1,1)-nominal['target']).square().mean()/.2**2
    gradient = -torch.cat([g.detach().flatten() for g in torch.autograd.grad(imitation,parameters)])
    assert float(gradient.norm()) > 0
    engine.panel.margin.copy_vector(torch,parameters,origin+distance*gradient/gradient.norm())
    control.requires_grad_(False)
    control = engine.as_actor(L,L.adapters(control))
    actual = torch.nn.utils.parameters_to_vector(control.steer_adapter.parameters()).detach()-origin
    relative = abs(float(actual.norm())-distance)/distance
    assert relative <= 1e-8
    return control,relative


def solve(logic, weighted, behavior, groups, label, nominal, audit, *, return_policies=False):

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
                           (score-score_before-score_guard)/score_scale])
        jacobian = np.stack(((radius*basis.T @ command_gradient).numpy()/width,
                             (radius*basis.T @ score_gradient).numpy()/score_scale))
        cached[key] = values,jacobian
        return values,jacobian

    x = initial_x
    trace = []
    status = 'ITERATION_LIMIT'
    for _ in range(12):
        values,jacobian = constraints(x)
        trace.append(dict(x=x.tolist(),constraints=values.tolist()))
        if np.all(values >= -1e-12):
            status = 'FINITE_CONSTRAINTS_SATISFIED'
            break
        next_x = minimum_norm_halfplanes(np,jacobian,jacobian @ x-values)
        if next_x is None or float(next_x @ next_x) > 1:
            status = 'NO_LOCAL_POINT_WITHIN_LOCKED_RADIUS'
            break
        x = next_x
    margin.copy_vector(torch,parameters,origin+radius*basis @ torch.from_numpy(x))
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
    gate = (status == 'FINITE_CONSTRAINTS_SATISFIED' and readout['endpoint_reached'] and changed_at_label
            and score >= score_before and float(delta.norm()) <= radius+1e-12)
    control,relative_norm_error = nominal_control(logic,weighted,nominal,float(delta.norm()))
    control_delta = torch.nn.utils.parameters_to_vector(control.steer_adapter.parameters()).detach()-origin
    control_commands = margin.projection.single_row_commands(logic,control,states,innovations).numpy()
    assert logic.same(commands[0][:,0],control_commands[:,0])
    assert relative_norm_error <= 1e-8
    control_changed = int((commands[0][:,1]!=control_commands[:,1]).sum())
    assert control_changed and control.phash()!=final.phash()
    result = dict(solver_success=status == 'FINITE_CONSTRAINTS_SATISFIED',solver_status=status,
                iterations=len(trace),trace=trace,evaluations=len(cached),
                initial_ppo_constraint_active=active,command_ppo_gradient_cosine=float(a @ p/(a.norm()*p.norm())),
                normalized_coordinates=x.tolist(),final_command=readout,
                radius=radius,delta_l2=float(delta.norm()),policy_sha256=final.phash(),
                ppo_before=score_before,ppo_after=score,ppo_change=score-score_before,
                drive_parameters_bitwise=True,drive_commands_bitwise=True,backbone_bitwise=True,
                changed_steer=changed,changed_at_label=changed_at_label,
                round_guard=rounding_guard,ppo_round_guard=score_guard,numerical_gate=gate,
                matched_imitation_control=dict(policy_sha256=control.phash(),delta_l2=float(control_delta.norm()),
                    relative_norm_error=relative_norm_error,changed_steer=control_changed,
                    command=margin.commands(logic,control,label),
                    ppo_score=margin.projection.ppo_objective(L,control,groups)))
    return (final,control,result) if return_policies else result


def main(audit):
    start = time.monotonic()
    stop = float(os.environ['STAGE_PRECHECK_STOP'])
    engine.parent.Resources.require_available()
    logic = engine.original.R.load_logic()
    engine.affinity(14)
    _,behavior,value,_,_ = engine.E.load_start(logic)
    nominal = engine.E.check.replay_features(logic,behavior)[0]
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
            solution=solve(logic,weighted,behavior,groups,label,nominal,audit)))
    assert time.time() < stop
    print(json.dumps(dict(state='FINAL_HEAD_JOINT_CONSTRAINT_PREFLIGHT',cases=cases,audit=audit,
        native=0,physics=0,formal_ppo_updates=0,actor_adam_steps=0,persisted_candidates=0,
        elapsed_s=time.monotonic()-start),indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    main(parser.parse_args().audit)

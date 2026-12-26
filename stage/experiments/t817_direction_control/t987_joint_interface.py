"""Training-only paired risk losses for a single recurrent navigation policy.

Use one shared history for the two sampled actions. The caller supplies measured
post-decision costs and a separately specified policy objective. Neither branch
selection nor a policy update is performed here. Keep the auxiliary head outside
the Actor and omit it from the deployment state dict.
"""
import math
import numpy as np
import torch as T

import t986_memory as memory


MODES = ("none", "blind", "absolute", "difference")


def make_head(actor):
    """Make a standalone, trainable T986 head. Read only Actor dtype/device."""
    ref = next(actor.parameters())
    # _initial draws the head independently of the encoder/memory values.
    dummy = {k: np.zeros(shape) for k, shape in zip(memory.KEYS, memory.SHAPES, strict=True)}
    values = memory._initial(dummy)[len(memory.KEYS):]
    with T.random.fork_rng(devices=[]):
        head = T.nn.Sequential(T.nn.Linear(77, 16, device="cpu"), T.nn.Tanh(),
                               T.nn.Linear(16, 1, device="cpu"), T.nn.Sigmoid())
    head = head.to(ref)
    with T.no_grad():
        for param, value in zip(head.parameters(), values, strict=True):
            param.copy_(T.from_numpy(value))
    return head


def prefix_hidden(actor, packets, lengths=None):
    """Replay right-padded recorded prefixes [time,batch,120 or 59] from reset.

    Lengths include the decision packet. The 59-vector convention is the
    packed T986 input, including the previous executed command. Detaching all
    recorded inputs prevents gradients through any action history. Only the
    encoder and memory participate in this replay.
    """
    if packets.ndim != 3 or packets.size(2) not in (59, 120):
        raise ValueError("expected [time,batch,120] or [time,batch,59] prefixes")
    n, batch, dim = packets.shape
    if not n or not batch:
        raise ValueError("empty prefixes")
    x = packets.detach().to(next(actor.parameters()))
    if lengths is None:
        lengths = T.full((batch,), n, device=x.device)
    else:
        lengths = T.as_tensor(lengths, device=x.device)
    if (lengths.shape != (batch,) or lengths.dtype not in (T.int32, T.int64)
            or not ((lengths >= 1) & (lengths <= n)).all()):
        raise ValueError("one integer packet count per prefix is required")
    if dim == 120:
        x = T.cat([1.-x[..., :48], x[..., 48:57], x[..., 117:119]], dim=-1)
    h = x.new_zeros((batch, 24))
    for k, packet in enumerate(x):
        active = (k < lengths)[:, None]
        # Ignore padding before any multiplications, even for NaN-filled tails.
        encoded = actor.encoder(T.where(active, packet, 0.))
        h = T.where(active, actor.memory(encoded, h), h)
    return h


def predict(head, h, actions, *, blind=False):
    """Two scalar costs per history. Only h and the training head take gradients."""
    if h.ndim != 2 or h.size(1) != 24 or not len(h) or actions.shape != (len(h), 2, 2):
        raise ValueError("expected a shared [batch,24] history and [batch,2,2] actions")
    a = actions.detach().to(h)
    if blind:
        a = T.zeros_like(a)
    d, s = a.split(1, dim=-1)
    shared = h[:, None, :].expand(-1, 2, -1)
    features = T.cat([shared, a, shared*d, shared*s, d.square(), d*s, s.square()], dim=-1)
    return head(features).squeeze(-1)


def loss(mode, head, h, actions, cost):
    """Scalar auxiliary loss, equally weighted by pair, with fixed labels/actions.

    Add to the measured policy loss before backpropagation, outside this module.
    With 'none' the result is a detached zero (no standalone backward).
    Use prefix_hidden or h produced from detached, recorded packets. A hidden
    state that already differentiates through online commands is inappropriate.
    """
    if mode not in MODES:
        raise ValueError(f"unknown risk supervision mode {mode!r}")
    if mode == "none":
        return h.new_zeros(())
    if cost.shape != (len(h), 2):
        raise ValueError("expected two observed future costs per history")
    errors = predict(head, h, actions, blind=mode == "blind") - cost.detach().to(h)
    if mode == "difference":
        return .25*(errors[:, 0]-errors[:, 1]).square().mean()
    return errors.square().mean()


def _norm(grads):
    return math.sqrt(sum(float(g.square().sum()) for g in grads if g is not None))


def synthetic():
    """Return JSON-ready CPU checks. No real traces, checkpoints or optimizer."""
    import t965_policy as policy
    old_deterministic = T.are_deterministic_algorithms_enabled()
    old_warn_only = T.is_deterministic_algorithms_warn_only_enabled()
    old_threads = T.get_num_threads()
    try:
        with T.random.fork_rng(devices=[]):
            actor = policy.make(T)
            return _synthetic_cpu(actor, policy)
    finally:
        T.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
        T.set_num_threads(old_threads)


def _synthetic_cpu(actor, policy):
    assert next(actor.parameters()).device.type == "cpu"
    start = policy.export(actor)
    rng = T.Generator(device="cpu").manual_seed(987)
    def draw(*shape):
        return T.rand(shape, dtype=T.float64, generator=rng)
    raw = draw(8, 5, 120).requires_grad_()
    lengths = T.tensor([8, 7, 4, 1, 6])
    packed = T.cat([1.-raw[:, :, :48], raw[:, :, 48:57], raw[:, :, 117:119]], 2)
    valid = T.arange(len(raw))[:,None] < lengths[None]
    padded = T.where(valid[:, :, None], packed, float("nan"))
    before = policy.forward(T, actor, raw.detach()).detach().clone()
    head = make_head(actor)
    saved_head = [p.detach().clone() for p in head.parameters()]
    h = prefix_hidden(actor, padded, lengths)
    T.testing.assert_close(h, prefix_hidden(actor, raw, lengths), rtol=0, atol=1.e-14)
    mu = actor.head(h)
    T.testing.assert_close(mu, before[lengths-1,T.arange(len(lengths))], rtol=0, atol=1.e-14)
    # Attach mock actions and labels to the command output. A missing detach
    # would create a spurious gradient into that output.
    actions = (draw(5, 2, 2)*2-1+mu[:,None]).tanh()
    cost = .1+.5*draw(5, 2)+.1*mu.sigmoid()
    scores = predict(head, h, actions)

    init = memory._initial(start)
    frozen = [T.from_numpy(v[None]) for v in init]
    with T.no_grad():
        ref = memory._forward(T, frozen, (packed.transpose(0,1)[None], valid.T[None],
                                          actions[None], cost[None]))[0]
        T.testing.assert_close(scores, ref, atol=1.e-13, rtol=0.)
        blind = predict(head, h, actions, blind=True)
        assert T.equal(blind[:,0], blind[:,1])
        assert T.equal(blind, predict(head, h, -actions, blind=True))
        assert (scores[:,0]-scores[:,1]).abs().max() > 1.e-6

    enc, mem, out, aux = (list(m.parameters()) for m in
                          (actor.encoder, actor.memory, actor.head, head))
    groups = (enc, mem, out, aux)
    names = ("encoder", "memory", "commands", "auxiliary_head")
    targets = enc+mem+out+aux+[actions,cost,raw]
    def grads(value):
        if not value.requires_grad:
            return [None]*len(targets)
        return T.autograd.grad(value, targets, allow_unused=True, retain_graph=True)
    def same(left, right):
        for v,w in zip(left, right, strict=True):
            if v is None or w is None:
                assert v is w
            else:
                T.testing.assert_close(v, w, rtol=0., atol=1.e-13)
    # A mock score-function term only tests the separation of gradient paths.
    sigma = mu.new_tensor([.40, .31])
    noise = (actions.detach().atanh()-mu[:,None])/sigma
    returns = draw(5, 2)
    policy_term = .5*(noise.square().sum(-1)*returns).mean()
    expected = grads(policy_term)
    cmd = slice(len(enc)+len(mem), len(enc)+len(mem)+len(out))
    assert _norm(expected[cmd])>0
    results = {}
    for mode in MODES:
        value = loss(mode,head,h,actions,cost)
        swapped = loss(mode,head,h,actions.flip(1),cost.flip(1))
        T.testing.assert_close(value,swapped,rtol=0.,atol=1.e-14)
        g = grads(value)
        same(g, grads(swapped))
        assert all(v is None for v in [*g[cmd],*g[-3:]])
        same(grads(policy_term+value)[cmd], expected[cmd])
        at, norms = 0, {}
        for name, parameters in zip(names,groups,strict=True):
            norms[name] = _norm(g[at:at+len(parameters)])
            at += len(parameters)
        assert all(math.isfinite(v) for v in norms.values())
        if mode == "none":
            assert all(v is None for v in g)
        else:
            assert all(norms[k]>0. for k in ("encoder","memory","auxiliary_head"))
        results[mode] = dict(loss=value.item(), gradient_norms=norms)
    common = (scores-cost.detach()).mean(1).square().mean()
    diff = loss("difference",head,h,actions,cost)
    absolute = loss("absolute",head,h,actions,cost)
    T.testing.assert_close(absolute, common+diff, rtol=0., atol=1.e-14)
    same(grads(absolute), grads(common+diff))
    shifted = loss("difference",head,h,actions,cost+.1*draw(5,1))
    T.testing.assert_close(diff, shifted, rtol=0., atol=1.e-14)
    same(grads(diff),grads(shifted))
    repeated = actions[:,:1].expand_as(actions)
    conflict = loss("difference",head,h,repeated,cost)
    ineffective = _norm(grads(conflict))
    assert conflict.item()>0 and ineffective<1.e-13
    assert all(p.grad is None for p in actor.parameters())
    assert all(T.equal(p,v) and p.grad is None for p,v in zip(aux,saved_head,strict=True))
    del head
    assert policy.export(actor)==start and T.equal(policy.forward(T,actor,raw.detach()).detach(),before)
    return dict(synthetic_only=True,physical_steps=0,actor_updates=0,auxiliary_updates=0,
                optimizer_steps=0,actor_parameters=sum(v.numel() for v in actor.parameters()),
                auxiliary_parameters=sum(v.numel() for v in aux),controls=results,
                t986_max_abs=float((scores.detach()-ref).abs().max()),
                decomposition_abs=abs((absolute-common-diff).item()),
                identical_action_gradient=ineffective,swap_invariant=True,
                common_label_shift_invariant=True,command_gradient_unchanged=True,
                actions_labels_and_packets_detached=True,head_removal_bit_exact=True,
                variable_length_reset=True,action_blind_invariant=True)

"""A new clipped-PPO residual and a training-only Monte Carlo value head."""
from pathlib import Path
import copy
import gzip
import io
import math
import sys
import types
import t764_common as C

sys.path.insert(0, str(C.ROOT / 'stage/experiments/t703_projected_local'))
import t703_actor as Base
torch, np, digest = Base.torch, Base.np, Base.digest
ARCH = 'T764_frozen_normal_body_conditional_AR1_PPO_6018_value185'
RHO = math.exp(-.2)


class CorrelatedGenerator:
    """Unit marginal variance; fixed one-second correlation time, reset per episode."""
    def __init__(self, rng):
        self.rng, self.previous = rng, None

    def normal(self, size):
        assert tuple(size) == (1, 2)
        innovation = self.rng.normal(size=size)
        value = innovation if self.previous is None else RHO*self.previous + math.sqrt(1-RHO**2)*innovation
        self.previous = value.copy()
        return value


def correlated_draws(seed, count):
    generator = CorrelatedGenerator(np.random.default_rng(seed))
    return np.vstack([generator.normal((1,2)) for _ in range(count)])

def checkpoint(path):
    return torch.load(io.BytesIO(gzip.decompress(Path(path).read_bytes())),
                      map_location='cpu', weights_only=False)

def build(p, path=None):
    before = dict(p, raw_sigma=[.05, .05])
    ref = p['base_model']
    assert C.sha(ref['path']) == ref['sha256']
    q = Base.frozen(before, ref['path'])
    assert q.phash() == ref['policy_hash']
    q.requires_grad_(False)
    original = q.location
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261128763)
        head = torch.nn.Sequential(torch.nn.Linear(184, 32), torch.nn.Tanh(),
                                   torch.nn.Linear(32, 2)).double()
        torch.nn.init.zeros_(head[-1].weight)
        torch.nn.init.zeros_(head[-1].bias)
        value = torch.nn.Linear(184, 1).double()
        torch.nn.init.zeros_(value.weight)
        torch.nn.init.zeros_(value.bias)
    q.add_module('ppo_head', head)
    q.p = dict(p, raw_sigma=[.15, .15])
    q._base_location = original
    def location(self, h, n):
        f = torch.cat([h, n], -1)
        return self._base_location(h, n) + .3 * torch.tanh(self.ppo_head(f))
    def phash(self):
        return digest(dict(architecture=ARCH, base=ref['sha256'],
                           head=self.ppo_head.state_dict(), sigma=[.15, .15],rho=RHO))
    q.location = types.MethodType(location, q)
    q.phash = types.MethodType(phash, q)
    original_step = q.step
    def step(self, x, hidden=None):
        previous_raw, previous_location = self.previous_raw, self.previous_location
        result = original_step(x, hidden)
        if self.sample:
            residual = self.previous_raw-self.previous_location
            scale = .15
            if previous_raw is not None:
                residual = residual-RHO*(previous_raw-previous_location)
                scale *= math.sqrt(1-RHO**2)
            lp = (-.5*(residual/scale).square()-math.log(scale)-.5*math.log(2*math.pi)).sum(-1)
            self.tape[-1]['logp'] = lp[0].detach().cpu().numpy().copy()
        return result
    q.step = types.MethodType(step,q)
    if path is not None:
        saved = checkpoint(path)
        assert saved['architecture'] == ARCH and saved['base_sha256'] == ref['sha256']
        q.ppo_head.load_state_dict(saved['joint']['head'])
        value.load_state_dict(saved['joint']['value'])
        assert q.phash() == saved['policy_hash']
    q.ppo_head.requires_grad_(True)
    return q, value

def frozen(p, path):
    q, _ = build(p, path)
    return q.eval().requires_grad_(False)

def make(p):
    q, v = build(p)
    ao = torch.optim.Adam(q.ppo_head.parameters(), lr=3e-4, foreach=False, fused=False)
    vo = torch.optim.Adam(v.parameters(), lr=1e-3, foreach=False, fused=False)
    return q, v, ao, vo

def state(obj):
    q, v, ao, vo = obj
    return copy.deepcopy(dict(head=q.ppo_head.state_dict(), value=v.state_dict(),
                              actor_opt=ao.state_dict(), value_opt=vo.state_dict()))

def export(obj, p, path, updates):
    joint = state(obj)
    b = io.BytesIO()
    torch.save(dict(architecture=ARCH, base_sha256=p['base_model']['sha256'],
                    joint=joint, joint_hash=digest(joint), policy_hash=obj[0].phash(),
                    updates=updates, no_body_copy=True), b)
    raw = b.getvalue()
    upper = len(raw) + len(raw)//4096 + len(raw)//16384 + 128
    assert upper <= 180000
    blob = gzip.compress(raw, mtime=0)
    assert len(blob) <= upper
    with Path(path).open('xb') as file:
        file.write(blob)
    return dict(path=str(path), sha256=C.sha(path), bytes=len(blob),
                serialization_upper=upper, joint_hash=digest(joint), policy_hash=obj[0].phash())

def features(q, a, check=True):
    h = torch.zeros((1, 1, 64), dtype=torch.float64)
    ff, bb, ll = [], [], []
    with torch.no_grad():
        for i, x in enumerate(a['states']):
            n = q.normalized(torch.tensor(x[None]))
            out, h = q.core(q.encoder(n)[None], h)
            f = torch.cat([out[0], n], -1)
            base = q._base_location(out[0], n)
            loc = base + .3 * torch.tanh(q.ppo_head(f))
            ff.append(f); bb.append(base); ll.append(loc)
    f, base, loc = torch.cat(ff), torch.cat(bb), torch.cat(ll)
    if check:
        assert np.array_equal(loc.numpy(), a['locations'])
        assert np.array_equal(np.clip(a['raw_actions'], -1, 1).astype(np.float32), a['actions'])
    return f, base, loc

def logp(loc, raw):
    # Condition on the actual past raw actions. During PPO both current and
    # previous candidate means participate in the conditional-density gradient.
    error = raw-loc
    residual = torch.cat([error[:1],error[1:]-RHO*error[:-1]],dim=0)
    scale = torch.full((len(loc),1),.15*math.sqrt(1-RHO**2),dtype=loc.dtype)
    scale[0] = .15
    return (-.5*(residual/scale).square()-scale.log()-.5*math.log(2*math.pi)).sum(-1)

def pack(obj, a):
    q, v, _, _ = obj
    f, b, loc = features(q, a)
    rewards = a['rewards']
    ret = np.zeros(len(rewards), np.float64)
    total = 0.
    for i in range(len(rewards)-1, -1, -1):
        total = float(rewards[i]) + q.p['gamma_native']**int(a['native_counts'][i]) * total
        ret[i] = total
    raw = torch.tensor(a['raw_actions'], dtype=torch.float64)
    with torch.no_grad():
        old = logp(loc, raw)
        advantage = torch.tensor(ret) - v(f)[:, 0]
    return dict(f=f, base=b, raw=raw, old=old, ret=torch.tensor(ret), adv=advantage)

def update(obj, packs, event, round_index, epochs=4):
    q, v, ao, vo = obj
    body = digest({k:t for k,t in q.state_dict().items() if not k.startswith('ppo_head.')})
    trace = []
    for epoch in range(epochs):
        ao.zero_grad(set_to_none=True); vo.zero_grad(set_to_none=True)
        actor_loss = torch.zeros((), dtype=torch.float64)
        value_loss = torch.zeros((), dtype=torch.float64)
        for x in packs:
            # Deployment uses one-row arithmetic; keep it for ratio reconstruction.
            loc = torch.cat([x['base'][i:i+1] + .3*torch.tanh(q.ppo_head(x['f'][i:i+1]))
                             for i in range(len(x['f']))])
            ratio = (logp(loc, x['raw']) - x['old']).exp()
            actor_loss -= torch.minimum(ratio*x['adv'], ratio.clamp(.8, 1.2)*x['adv']).mean()/len(packs)
            value_loss += .5*(v(x['f'])[:,0]-x['ret']).square().mean()/len(packs)
        assert torch.isfinite(actor_loss) and torch.isfinite(value_loss)
        actor_loss.backward(); value_loss.backward()
        an = float(torch.nn.utils.clip_grad_norm_(q.ppo_head.parameters(), 1., error_if_nonfinite=True))
        vn = float(torch.nn.utils.clip_grad_norm_(v.parameters(), 1., error_if_nonfinite=True))
        assert an > 0 and vn > 0
        gh = digest([t.grad for t in list(q.ppo_head.parameters()) + list(v.parameters())])
        event('BEFORE', round_index, epoch)
        ao.step(); vo.step()
        event('AFTER', round_index, epoch)
        trace.append(dict(actor_loss=float(actor_loss.detach()), value_loss=float(value_loss.detach()),
                          actor_norm=an, value_norm=vn, gradient_hash=gh))
    assert body == digest({k:t for k,t in q.state_dict().items() if not k.startswith('ppo_head.')})
    return trace

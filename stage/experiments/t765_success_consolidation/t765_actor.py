"""Behavioral consolidation of retained native successful trajectories."""
from pathlib import Path
import copy
import gzip
import io
import sys
import types
import t765_common as C

sys.path.insert(0, str(C.ROOT / 'stage/experiments/t764_correlated_ppo'))
import t764_actor as Previous

torch, np, digest = Previous.torch, Previous.np, Previous.digest
ARCH = 'T765_frozen_normal_body_success_consolidation_residual5986'


def checkpoint(path):
    return torch.load(io.BytesIO(gzip.decompress(Path(path).read_bytes())),
                      map_location='cpu', weights_only=False)


def build(protocol, path=None):
    reference = protocol['base_model']
    assert C.sha(reference['path']) == reference['sha256']
    policy = Previous.Base.frozen(dict(protocol, raw_sigma=[.05, .05]), reference['path'])
    assert policy.phash() == reference['policy_hash']
    policy.requires_grad_(False)
    original_location = policy.location
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261128763)
        head = torch.nn.Sequential(torch.nn.Linear(184, 32), torch.nn.Tanh(),
                                   torch.nn.Linear(32, 2)).double()
        torch.nn.init.zeros_(head[-1].weight)
        torch.nn.init.zeros_(head[-1].bias)
    policy.add_module('ppo_head', head)
    policy.p = dict(protocol, raw_sigma=[.15, .15])
    policy._base_location = original_location

    def location(self, hidden, observation):
        features = torch.cat([hidden, observation], -1)
        return self._base_location(hidden, observation) + .3 * torch.tanh(self.ppo_head(features))

    def phash(self):
        return digest(dict(architecture=ARCH, base=reference['sha256'],
                           head=self.ppo_head.state_dict(), sigma=[.15, .15]))

    policy.location = types.MethodType(location, policy)
    policy.phash = types.MethodType(phash, policy)
    if path is not None:
        saved = checkpoint(path)
        assert saved['architecture'] == ARCH and saved['base_sha256'] == reference['sha256']
        policy.ppo_head.load_state_dict(saved['joint']['head'])
        assert policy.phash() == saved['policy_hash']
    policy.ppo_head.requires_grad_(True)
    return policy


def frozen(protocol, path):
    return build(protocol, path).eval().requires_grad_(False)


def make(protocol):
    policy = build(protocol)
    optimizer = torch.optim.Adam(policy.ppo_head.parameters(), lr=3e-4, foreach=False, fused=False)
    return policy, optimizer


def state(obj):
    policy, optimizer = obj
    return copy.deepcopy(dict(head=policy.ppo_head.state_dict(), actor_opt=optimizer.state_dict()))


def export(obj, protocol, path, updates):
    joint = state(obj)
    buffer = io.BytesIO()
    torch.save(dict(architecture=ARCH, base_sha256=protocol['base_model']['sha256'],
                    joint=joint, joint_hash=digest(joint), policy_hash=obj[0].phash(),
                    updates=updates, no_body_copy=True), buffer)
    raw = buffer.getvalue()
    upper = len(raw) + len(raw)//4096 + len(raw)//16384 + 128
    assert upper <= 180000
    blob = gzip.compress(raw, mtime=0)
    with Path(path).open('xb') as file:
        file.write(blob)
    return dict(path=str(path), sha256=C.sha(path), bytes=len(blob),
                serialization_upper=upper, joint_hash=digest(joint), policy_hash=obj[0].phash())


def features(policy, arrays, check=True):
    return Previous.features(policy, arrays, check)


def corpus(protocol):
    policy = build(protocol).eval()
    packs = []
    for entry in protocol['successful_records']:
        assert C.sha(entry['path']) == entry['sha256']
        with np.load(entry['path'], allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
        feature, base, _ = features(policy, arrays, check=False)
        packs.append(dict(features=feature, base=base,
                          target=torch.tensor(arrays['raw_actions'], dtype=torch.float64),
                          sector=entry['sector']))
    return packs


def loss(policy, packs):
    sectors = sorted({pack['sector'] for pack in packs})
    total = torch.zeros((), dtype=torch.float64)
    for sector in sectors:
        group = [pack for pack in packs if pack['sector'] == sector]
        for pack in group:
            prediction = pack['base'] + .3 * torch.tanh(policy.ppo_head(pack['features']))
            total += (prediction - pack['target']).square().mean() / (len(sectors) * len(group))
    return total


def update(obj, packs, event, steps):
    policy, optimizer = obj
    body = digest({name: tensor for name, tensor in policy.state_dict().items()
                   if not name.startswith('ppo_head.')})
    trace = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        objective = loss(policy, packs)
        assert torch.isfinite(objective)
        objective.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(policy.ppo_head.parameters(), 1., error_if_nonfinite=True))
        assert norm > 0
        gradient_hash = digest([parameter.grad for parameter in policy.ppo_head.parameters()])
        event('BEFORE', step)
        optimizer.step()
        event('AFTER', step)
        trace.append(dict(step=step, loss=float(objective.detach()), gradient_norm=norm,
                          gradient_hash=gradient_hash, joint_hash=digest(state(obj))))
    assert body == digest({name: tensor for name, tensor in policy.state_dict().items()
                           if not name.startswith('ppo_head.')})
    return trace

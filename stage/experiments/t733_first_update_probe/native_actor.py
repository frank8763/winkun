"""Native single-Actor adapter. Inert until explicitly instantiated/loaded.

The historical 64-D carry payload is zero padding, NOT a learned recurrent state.
All trainable Actor parameters belong to td3_core.Actor.net.
"""
from pathlib import Path
import gzip
import hashlib
import io
import json
import math
import numpy as np
import torch
from td3_core import Actor as FullActor

ARCH = 'T732_full120_MLP128_128_TD3_no_frozen_policy_no_GRU'
EDGE = (1. + float(np.nextafter(np.float32(1), np.float32(0)))) / 2


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def policy_digest(state, sigma):
    h = hashlib.sha256(json.dumps(dict(architecture=ARCH, sigma=sigma), sort_keys=True).encode())
    for name, tensor in sorted(state.items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, str(a.dtype), list(a.shape)]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def density(location, raw, atom, sigma):
    sd = location.new_tensor(sigma)
    interior = -.5*((raw.detach()-location)/sd).square()-sd.log()-.5*math.log(2*math.pi)
    return torch.where(atom < 0, torch.special.log_ndtr((-EDGE-location)/sd),
        torch.where(atom > 0, torch.special.log_ndtr((location-EDGE)/sd), interior)).sum(-1)


class Actor(FullActor):
    def __init__(self, p):
        super().__init__(p['input_mean'], p['input_scale'])
        self.p = dict(p)
        self.sample, self.rng = False, None
        self.reset_noise()

    def reset_noise(self):
        self.tape = []
        self.previous_raw = self.previous_location = None

    def phash(self):
        return policy_digest(self.state_dict(), self.p['raw_sigma'])

    def location(self, hidden, normalized):
        return self.net(normalized)

    def sequence(self, x):
        return self.forward(x)

    def step(self, x, hidden=None):
        assert x.shape == (1,120) and (hidden is None or not hidden.any())
        location = self.forward(x)
        z = np.zeros((1,2)) if not self.sample else self.rng.normal(size=(1,2))
        raw = location.detach() + location.new_tensor(z)*location.new_tensor(self.p['raw_sigma'])
        atom = torch.where(raw >= EDGE, 1, torch.where(raw <= -EDGE, -1, 0)).to(torch.int8)
        action = raw.clamp(-1,1).float()
        assert torch.equal(atom.abs()==1, action.abs()==1)
        lp = density(location,raw,atom,self.p['raw_sigma']) if self.sample else torch.zeros(1,dtype=torch.float64)
        self.tape.append(dict(innovations=z[0].copy(),raw_actions=raw[0].cpu().numpy().copy(),
            atom=atom[0].cpu().numpy().copy(),locations=location[0].detach().cpu().numpy().copy(),
            logp=lp[0].detach().cpu().numpy().copy(),stochastic=np.asarray(self.sample,np.uint8)))
        self.previous_raw, self.previous_location = raw, location.detach()
        return action, location, x.new_zeros((1,1,64),dtype=torch.float64), location


def checkpoint(path):
    return torch.load(io.BytesIO(gzip.decompress(Path(path).read_bytes())),
                      map_location='cpu',weights_only=False)


def frozen(p, path):
    item = checkpoint(path)
    assert item['architecture'] == ARCH
    state = item['joint_state']['actor']
    configuration = dict(p, input_mean=state['mean'].tolist(),input_scale=state['scale'].tolist(),
                         raw_sigma=item['actor_configuration']['raw_sigma'])
    q = Actor(configuration).eval().requires_grad_(False)
    q.load_state_dict(state)
    assert q.phash() == item['policy_hash']
    return q


def export(learner_actor, p, path, joint_digest):
    state = {k:v.detach().cpu().clone() for k,v in learner_actor.state_dict().items()}
    policy_hash = policy_digest(state,p['raw_sigma'])
    joint_hash = joint_digest(dict(actor=state))
    item = dict(architecture=ARCH,joint_state=dict(actor=state),policy_hash=policy_hash,joint_hash=joint_hash,
        actor_configuration=dict(raw_sigma=p['raw_sigma']),new_RL=True,
        full_trainable_actor_parameters=32258,train_GRU=False,zero_carry_padding=True,
        runtime_teacher=False,frozen_parent_policy=False)
    stream=io.BytesIO();torch.save(item,stream)
    blob=gzip.compress(stream.getvalue(),mtime=0)
    assert len(blob)<2**20
    with Path(path).open('xb') as file:file.write(blob)
    return dict(path=str(path),sha256=sha(path),bytes=len(blob),policy_hash=policy_hash,joint_hash=joint_hash,
                raw_sigma=p['raw_sigma'])

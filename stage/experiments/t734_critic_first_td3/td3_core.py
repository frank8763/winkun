"""Inert full-network TD3 learner; no environment, launch, or update on import.

Stage adaptation of https://github.com/sfujim/TD3/blob/master/TD3.py.
120-D native observation packet -> fully trainable MLP -> native commands.
No frozen policy, teacher, task selector, recurrent state, or old-task loss.
"""
import copy
import torch


class Actor(torch.nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float64).clone())
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float64).clone())
        assert self.mean.shape == self.scale.shape == (120,)
        assert torch.isfinite(self.mean).all() and (self.scale > 0).all()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(120, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 2), torch.nn.Tanh()).double()

    def normalized(self, observation):
        return ((observation.double() - self.mean) / self.scale).clamp(-10, 10)

    def forward(self, observation):
        return self.net(self.normalized(observation))


class TwinCritic(torch.nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float64).clone())
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float64).clone())
        def network():
            return torch.nn.Sequential(
                torch.nn.Linear(122, 128), torch.nn.ReLU(),
                torch.nn.Linear(128, 128), torch.nn.ReLU(),
                torch.nn.Linear(128, 1)).double()
        self.q1, self.q2 = network(), network()

    def features(self, observation, action):
        x = ((observation.double() - self.mean) / self.scale).clamp(-10, 10)
        return torch.cat((x, action.double()), dim=-1)

    def forward(self, observation, action):
        x = self.features(observation, action)
        return self.q1(x), self.q2(x)


class Learner:
    def __init__(self, mean, scale, seed, actor_lr=1e-3, critic_lr=1e-3, actor_start_after_critic=1024):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = Actor(mean, scale)
            self.critic = TwinCritic(mean, scale)
        assert sum(x.numel() for x in self.actor.parameters()) == 32258
        assert sum(x.numel() for x in self.critic.parameters()) == 64770
        assert all(x.requires_grad for x in self.actor.parameters())
        assert all(x.requires_grad for x in self.critic.parameters())
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr,
                                                foreach=False, fused=False)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr,
                                                 foreach=False, fused=False)
        self.generator = torch.Generator(device='cpu').manual_seed(seed + 1)
        self.critic_steps = self.actor_steps = 0
        self.actor_start_after_critic = int(actor_start_after_critic)
        assert self.actor_start_after_critic == 1024

    @staticmethod
    def assert_gradients(module):
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None, ('Detached parameter', name)
            assert torch.isfinite(parameter.grad).all(), ('Nonfinite gradient', name)

    def update(self, batch, guard, event):
        """One twin-critic Adam call; delayed Actor and target update every two calls.

        discount is gamma_native**actual_native_count, ZERO for all finite task
        terminals (including the original finite-horizon timeout). Administrative
        censoring is excluded by the caller, never converted to successful data.
        Replay actions are the actual executed float32-clipped commands.
        """
        guard()
        state, action, reward, next_state, discount = batch
        assert state.ndim == 2 and state.shape[1] == 120
        assert next_state.shape == state.shape and action.shape == (len(state), 2)
        assert reward.shape == discount.shape == (len(state), 1)
        assert all(torch.isfinite(x).all() for x in batch)
        assert action.abs().max() <= 1 and (discount >= 0).all() and (discount <= 1).all()
        with torch.no_grad():
            noise = torch.randn(action.shape, generator=self.generator,
                                dtype=torch.float64).mul(.2).clamp(-.5, .5)
            target_action = (self.actor_target(next_state) + noise).clamp(-1, 1)
            a, b = self.critic_target(next_state, target_action)
            target = reward + discount * torch.minimum(a, b)
        a, b = self.critic(state, action)
        critic_loss = (a - target).square().mean() + (b - target).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.assert_gradients(self.critic)
        event('critic', 'BEFORE', self.critic_steps)
        self.critic_optimizer.step()
        event('critic', 'AFTER', self.critic_steps)
        self.critic_steps += 1
        actor_loss = None
        if self.critic_steps % 2 == 0 and self.critic_steps > self.actor_start_after_critic:
            guard()
            self.critic.requires_grad_(False)
            try:
                actor_loss = -self.critic.q1(self.critic.features(state, self.actor(state))).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.assert_gradients(self.actor)
                event('actor', 'BEFORE', self.actor_steps)
                self.actor_optimizer.step()
                event('actor', 'AFTER', self.actor_steps)
                self.actor_steps += 1
            finally:
                self.critic.requires_grad_(True)
            with torch.no_grad():
                for target_module, live in ((self.actor_target, self.actor),):
                    for target_parameter, parameter in zip(target_module.parameters(), live.parameters()):
                        target_parameter.mul_(.995).add_(parameter, alpha=.005)
        # Preserve the critic-target even-clock EMA during the actor-only embargo.
        if self.critic_steps % 2 == 0:
            with torch.no_grad():
                for target_parameter, parameter in zip(self.critic_target.parameters(), self.critic.parameters()):
                    target_parameter.mul_(.995).add_(parameter, alpha=.005)
        assert all(torch.isfinite(x).all() for m in (self.actor, self.critic) for x in m.parameters())
        return dict(critic_loss=float(critic_loss.detach()),
                    actor_loss=None if actor_loss is None else float(actor_loss.detach()),
                    critic_steps=self.critic_steps, actor_steps=self.actor_steps)

    def state(self):
        return copy.deepcopy(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
            actor_target=self.actor_target.state_dict(), critic_target=self.critic_target.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
            generator=self.generator.get_state(), actor_steps=self.actor_steps, critic_steps=self.critic_steps,
            actor_start_after_critic=self.actor_start_after_critic))

    def load(self, state):
        assert state['actor_start_after_critic']==self.actor_start_after_critic
        for key in ('actor', 'critic', 'actor_target', 'critic_target',
                    'actor_optimizer', 'critic_optimizer'):
            getattr(self, key).load_state_dict(copy.deepcopy(state[key]))
        self.generator.set_state(state['generator'])
        self.actor_steps, self.critic_steps = state['actor_steps'], state['critic_steps']

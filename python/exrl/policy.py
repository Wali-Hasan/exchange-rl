"""The agent: a small MLP with two categorical heads (bid, ask) and a value head."""
import math

import torch
from torch import nn


class Policy(nn.Module):
    """All parameters live in one float32 vector, `flat`, and all gradients in another, `flat_grad`.

    The layers hold views into them, so a gradient needs no packing before an all-reduce and the optimizer
    steps a single tensor. The same seed gives the same weights.
    """

    def __init__(self, obs_dim, n_actions, hidden=(64, 64), seed=0):
        super().__init__()
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, tuple(hidden)
        gen = torch.Generator().manual_seed(seed)
        layers, width = [], obs_dim
        for h in hidden:
            layers += [_linear(width, h, math.sqrt(2), gen), nn.ReLU()]
            width = h
        self.trunk = nn.Sequential(*layers)
        self.actor = _linear(width, 2 * n_actions, 0.01, gen)  # near-uniform at the start
        self.critic = _linear(width, 1, 1.0, gen)
        # The critic predicts returns with this mean and scale taken out. See set_return_scale.
        self.register_buffer("ret_mean", torch.zeros(()))
        self.register_buffer("ret_std", torch.ones(()))
        self._flatten()

    def _flatten(self):
        params = list(self.parameters())
        size = sum(p.numel() for p in params)
        self.flat = torch.empty(size)
        self.flat_grad = torch.zeros(size)
        i = 0
        for p in params:
            j = i + p.numel()
            self.flat[i:j] = p.data.reshape(-1)
            p.data = self.flat[i:j].view_as(p)
            p.grad = self.flat_grad[i:j].view_as(p)  # backward adds into this in place
            i = j

    def forward(self, obs):
        """Log-probabilities [B, 2, n_actions] and normalised values [B]."""
        h = self.trunk(obs)
        logits = self.actor(h).view(-1, 2, self.n_actions)
        return torch.log_softmax(logits, dim=-1), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, uniforms):
        """Sample by inverting the CDF with the given uniforms [B, 2].

        Returns action [B, 2], the joint log-probability [B] and the value [B] in reward units.
        """
        logp, value = self(obs)
        cdf = logp.exp().cumsum(-1)
        action = (cdf <= uniforms.unsqueeze(-1)).sum(-1).clamp_(max=self.n_actions - 1)
        return action, joint_logp(logp, action), value * self.ret_std + self.ret_mean

    @torch.no_grad()
    def value(self, obs):
        return self(obs)[1] * self.ret_std + self.ret_mean

    @torch.no_grad()
    def probs(self, obs, greedy=False):
        """Action probabilities [B, 2, n_actions]. greedy puts all the mass on the most likely action."""
        logp, _ = self(torch.as_tensor(obs, dtype=torch.float32))
        if greedy:
            return nn.functional.one_hot(logp.argmax(-1), self.n_actions).to(logp.dtype)
        return logp.exp()

    @torch.no_grad()
    def set_return_scale(self, mean, std):
        """Change the scale the critic works in without changing what it predicts in reward units."""
        self.critic.weight.mul_(self.ret_std / std)
        self.critic.bias.mul_(self.ret_std).add_(self.ret_mean - mean).div_(std)
        self.ret_mean.fill_(mean)
        self.ret_std.fill_(std)


def _linear(n_in, n_out, gain, gen):
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, gain, generator=gen)
    nn.init.zeros_(layer.bias)
    return layer


def joint_logp(logp, action):
    """log pi(bid) + log pi(ask) for actions [B, 2]."""
    return logp.gather(-1, action.unsqueeze(-1)).squeeze(-1).sum(-1)


def table(policy, params, greedy=False):
    """The policy as a probability table [T, 2Q+1, 2, n_actions] for exact.evaluate."""
    from .exact import obs_grid
    probs = policy.probs(obs_grid(params), greedy).double().numpy()
    return probs.reshape(params.T, 2 * params.Q + 1, 2, params.n_actions)

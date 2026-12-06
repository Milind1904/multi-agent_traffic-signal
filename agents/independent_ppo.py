"""Baseline #2: Independent PPO. Each intersection gets its own
actor-critic network, trained with its own PPO update, using only its own
local observation -- zero communication between agents. This is the
"ignore the other agents exist" baseline: in a multi-agent environment
the world each agent sees is non-stationary (other agents are changing
their behavior too, out from under this agent's policy), which is
precisely the failure mode the communication-based methods (CoLight,
and this project's demand-gated version) are built to fix. Comparing
against this baseline is what makes that improvement visible.
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        h = self.shared(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


class IndependentPPOAgents:
    def __init__(self, obs_dims: dict, num_actions: dict, hidden: int = 64,
                 lr: float = 3e-4, device: str = "cpu"):
        self.device = device
        self.agent_ids = list(obs_dims.keys())
        self.nets = {
            aid: ActorCritic(obs_dims[aid], num_actions[aid], hidden).to(device)
            for aid in self.agent_ids
        }
        self.optimizers = {
            aid: torch.optim.Adam(net.parameters(), lr=lr) for aid, net in self.nets.items()
        }

    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = False):
        actions, log_probs, values = {}, {}, {}
        for aid, o in obs.items():
            o_t = torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.nets[aid](o_t)
            dist = Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            actions[aid] = int(action.item())
            log_probs[aid] = float(dist.log_prob(action).item())
            values[aid] = float(value.item())
        return actions, log_probs, values

    @torch.no_grad()
    def value_of(self, aid: str, obs):
        o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        _, value = self.nets[aid](o_t)
        return float(value.item())

    def evaluate(self, aid: str, obs_batch: torch.Tensor, action_batch: torch.Tensor):
        logits, values = self.nets[aid](obs_batch)
        dist = Categorical(logits=logits)
        return dist.log_prob(action_batch), values, dist.entropy()

    def save(self, path: str):
        torch.save({aid: net.state_dict() for aid, net in self.nets.items()}, path)

    def load(self, path: str):
        state = torch.load(path, map_location=self.device)
        for aid, sd in state.items():
            self.nets[aid].load_state_dict(sd)

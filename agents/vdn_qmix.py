"""Baseline #3: Value Decomposition Networks (VDN). A CTDE, value-based
method with no explicit graph communication: each agent has its own
Q-network Q_i(o_i, a_i), and the joint value is just their sum,
Q_tot = sum_i Q_i. Training minimizes a single TD error on Q_tot against
the *team* (summed) reward -- gradients flow back into each Q_i -- but
because Q_tot is a plain sum, argmax_a Q_tot decomposes into independent
per-agent argmaxes, which is exactly what lets each agent act using only
its own Q_i at execution time (centralized training, decentralized
execution).
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, obs):
        return self.net(obs)


class ReplayBuffer:
    def __init__(self, capacity: int = 20000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int):
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


class VDNAgents:
    def __init__(self, obs_dims: dict, num_actions: dict, hidden: int = 64,
                 lr: float = 1e-3, gamma: float = 0.99, device: str = "cpu"):
        self.agent_ids = list(obs_dims.keys())
        self.num_actions = num_actions
        self.gamma = gamma
        self.device = device
        self.q_nets = {aid: QNet(obs_dims[aid], num_actions[aid], hidden).to(device)
                       for aid in self.agent_ids}
        self.target_nets = {aid: QNet(obs_dims[aid], num_actions[aid], hidden).to(device)
                            for aid in self.agent_ids}
        for aid in self.agent_ids:
            self.target_nets[aid].load_state_dict(self.q_nets[aid].state_dict())
        params = [p for net in self.q_nets.values() for p in net.parameters()]
        self.optimizer = torch.optim.Adam(params, lr=lr)
        self.buffer = ReplayBuffer()

    @torch.no_grad()
    def act(self, obs: dict, epsilon: float = 0.0):
        actions = {}
        for aid, o in obs.items():
            if random.random() < epsilon:
                actions[aid] = random.randrange(self.num_actions[aid])
            else:
                o_t = torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
                q = self.q_nets[aid](o_t)
                actions[aid] = int(torch.argmax(q, dim=-1).item())
        return actions

    def store(self, obs, actions, rewards, next_obs, done):
        self.buffer.push(obs, actions, sum(rewards.values()), next_obs, done)

    def update(self, batch_size: int = 64):
        if len(self.buffer) < batch_size:
            return None
        batch = self.buffer.sample(batch_size)
        team_rewards = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=self.device)

        q_tot = torch.zeros(len(batch), device=self.device)
        target_tot = torch.zeros(len(batch), device=self.device)
        for aid in self.agent_ids:
            obs_b = torch.as_tensor(np.array([b[0][aid] for b in batch]), dtype=torch.float32, device=self.device)
            actions_b = torch.as_tensor([b[1][aid] for b in batch], dtype=torch.long, device=self.device)
            next_obs_b = torch.as_tensor(np.array([b[3][aid] for b in batch]), dtype=torch.float32, device=self.device)

            q_sa = self.q_nets[aid](obs_b).gather(1, actions_b.unsqueeze(1)).squeeze(1)
            q_tot = q_tot + q_sa
            with torch.no_grad():
                target_tot = target_tot + self.target_nets[aid](next_obs_b).max(dim=1).values

        target = team_rewards + self.gamma * target_tot * (1 - dones)
        loss = F.mse_loss(q_tot, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self):
        for aid in self.agent_ids:
            self.target_nets[aid].load_state_dict(self.q_nets[aid].state_dict())

    def save(self, path: str):
        torch.save({aid: net.state_dict() for aid, net in self.q_nets.items()}, path)

    def load(self, path: str):
        state = torch.load(path, map_location=self.device)
        for aid, sd in state.items():
            self.q_nets[aid].load_state_dict(sd)
            self.target_nets[aid].load_state_dict(sd)

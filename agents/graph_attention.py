"""Baseline #4: CoLight-style graph-attention communication. A single
shared network across all agents: each intersection's local state is
embedded, then a graph-attention layer lets it attend over its neighbors'
embeddings (learned, static-in-spirit attention weights) before acting.

This module is written so Phase 3's actual contribution -- demand-aware
attention gating -- is a one-line change: GraphAttentionPolicy's
`use_demand_gate` flag multiplies a congestion-pressure-based gate into
the attention score before the softmax (see 2.2 in docs/PROJECT_PLAN.md).
With the flag off, this is exactly baseline #4; with it on, it's this
project's method. Same architecture otherwise, which is what makes the
gate-on/gate-off ablation in Phase 4 meaningful.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def build_adjacency(net, agent_ids, k: int = 2):
    """k-nearest-neighbor adjacency between agents, by straight-line
    distance between their junction centroids in the net's local
    coordinates. Returns a dict aid -> list of neighbor aids."""
    centroids = {}
    for aid in agent_ids:
        tls = net.getTLS(aid)
        xs, ys = [], []
        for e in tls.getEdges():
            for lane in e.getLanes():
                for x, y in lane.getShape():
                    xs.append(x)
                    ys.append(y)
        centroids[aid] = (sum(xs) / len(xs), sum(ys) / len(ys))

    adjacency = {}
    for aid in agent_ids:
        others = [o for o in agent_ids if o != aid]
        others.sort(key=lambda o: (centroids[o][0] - centroids[aid][0]) ** 2
                     + (centroids[o][1] - centroids[aid][1]) ** 2)
        adjacency[aid] = others[:k]
    return adjacency


class GraphAttentionPolicy(nn.Module):
    def __init__(self, max_lanes: int, num_actions: int, emb_dim: int = 32,
                 use_demand_gate: bool = False):
        super().__init__()
        self.max_lanes = max_lanes
        self.num_actions = num_actions
        self.use_demand_gate = use_demand_gate

        in_dim = max_lanes * 2 + num_actions + 1  # padded queue + mask + phase + time
        self.encoder = nn.Sequential(nn.Linear(in_dim, emb_dim), nn.ReLU())
        self.attn_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.attn_score = nn.Linear(emb_dim * 2, 1)
        self.combine = nn.Sequential(nn.Linear(emb_dim * 2, emb_dim), nn.ReLU())
        self.actor = nn.Linear(emb_dim, num_actions)
        self.critic = nn.Linear(emb_dim, 1)

    def forward(self, queue_padded, mask, phase, time_frac, adjacency_mask):
        """
        queue_padded, mask: (B, N, max_lanes)
        phase: (B, N, num_actions)
        time_frac: (B, N, 1)
        adjacency_mask: (N, N) -- 1 where j is a neighbor of i (or i==j), else 0
        """
        x = torch.cat([queue_padded, mask, phase, time_frac], dim=-1)
        e = self.encoder(x)  # (B, N, emb)
        wh = self.attn_proj(e)  # (B, N, emb)

        B, N, emb = wh.shape
        wh_i = wh.unsqueeze(2).expand(B, N, N, emb)
        wh_j = wh.unsqueeze(1).expand(B, N, N, emb)
        scores = torch.nn.functional.leaky_relu(
            self.attn_score(torch.cat([wh_i, wh_j], dim=-1)).squeeze(-1)
        )  # (B, N, N)

        if self.use_demand_gate:
            pressure = (queue_padded * mask).sum(dim=-1)  # (B, N)
            gate = torch.sigmoid(pressure.unsqueeze(1) - pressure.unsqueeze(2))  # (B,N,N): j - i
            scores = scores * gate

        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(adjacency_mask.unsqueeze(0) == 0, neg_inf)
        alpha = torch.softmax(scores, dim=-1)  # (B, N, N)
        context = torch.bmm(alpha, wh)  # (B, N, emb)

        h = self.combine(torch.cat([e, context], dim=-1))  # (B, N, emb)
        logits = self.actor(h)  # (B, N, num_actions)
        values = self.critic(h).squeeze(-1)  # (B, N)
        return logits, values


class SharedGraphPPOAgents:
    """Wraps GraphAttentionPolicy to match the interface training/train.py
    and the evaluation scripts expect, but -- unlike IndependentPPOAgents
    -- all agents share one network and one optimizer, and every forward
    pass is joint (it needs every agent's observation to compute
    attention), not per-agent."""

    def __init__(self, obs_dims: dict, num_actions: dict, adjacency: dict,
                 emb_dim: int = 32, lr: float = 3e-4, device: str = "cpu",
                 use_demand_gate: bool = False):
        self.agent_ids = list(obs_dims.keys())
        self.device = device
        assert len(set(num_actions.values())) == 1, (
            "SharedGraphPPOAgents assumes a uniform action space across agents")
        self.num_actions = next(iter(num_actions.values()))
        self.queue_len = {aid: obs_dims[aid] - self.num_actions - 1 for aid in self.agent_ids}
        self.max_lanes = max(self.queue_len.values())

        n = len(self.agent_ids)
        adj = torch.zeros(n, n)
        for i, aid in enumerate(self.agent_ids):
            adj[i, i] = 1.0
            for nb in adjacency.get(aid, []):
                if nb in self.agent_ids:
                    adj[i, self.agent_ids.index(nb)] = 1.0
        self.adjacency_mask = adj.to(device)

        self.net = GraphAttentionPolicy(self.max_lanes, self.num_actions, emb_dim,
                                         use_demand_gate).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    def _encode(self, obs_per_agent: dict, batch_size: int):
        """obs_per_agent[aid]: np.ndarray shaped (batch_size, obs_dim_aid).
        Returns tensors shaped (batch_size, N, ...) in self.agent_ids order."""
        n = len(self.agent_ids)
        queue = np.zeros((batch_size, n, self.max_lanes), dtype=np.float32)
        mask = np.zeros((batch_size, n, self.max_lanes), dtype=np.float32)
        phase = np.zeros((batch_size, n, self.num_actions), dtype=np.float32)
        time_frac = np.zeros((batch_size, n, 1), dtype=np.float32)
        for i, aid in enumerate(self.agent_ids):
            o = np.asarray(obs_per_agent[aid])
            ql = self.queue_len[aid]
            queue[:, i, :ql] = o[:, :ql]
            mask[:, i, :ql] = 1.0
            phase[:, i, :] = o[:, ql:ql + self.num_actions]
            time_frac[:, i, 0] = o[:, -1]
        to_t = lambda a: torch.as_tensor(a, device=self.device)  # noqa: E731
        return to_t(queue), to_t(mask), to_t(phase), to_t(time_frac)

    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = False):
        obs_1 = {aid: obs[aid][None, :] for aid in self.agent_ids}
        queue, mask, phase, time_frac = self._encode(obs_1, batch_size=1)
        logits, values = self.net(queue, mask, phase, time_frac, self.adjacency_mask)
        actions, log_probs, values_out = {}, {}, {}
        for i, aid in enumerate(self.agent_ids):
            dist = Categorical(logits=logits[0, i].unsqueeze(0))
            action = torch.argmax(logits[0, i]).unsqueeze(0) if deterministic else dist.sample()
            actions[aid] = int(action.item())
            log_probs[aid] = float(dist.log_prob(action).item())
            values_out[aid] = float(values[0, i].item())
        return actions, log_probs, values_out

    @torch.no_grad()
    def value_of_all(self, obs: dict):
        _, _, values = self.act(obs, deterministic=True)
        return values

    def evaluate_joint(self, obs_batch: dict, actions_batch: dict):
        """obs_batch[aid]: np.ndarray (B, obs_dim_aid); actions_batch[aid]: (B,) long array.
        Returns dict aid -> (log_probs, values, entropy), each shape (B,)."""
        batch_size = len(actions_batch[self.agent_ids[0]])
        queue, mask, phase, time_frac = self._encode(obs_batch, batch_size)
        logits, values = self.net(queue, mask, phase, time_frac, self.adjacency_mask)
        out = {}
        for i, aid in enumerate(self.agent_ids):
            dist = Categorical(logits=logits[:, i, :])
            actions_t = torch.as_tensor(actions_batch[aid], dtype=torch.long, device=self.device)
            out[aid] = (dist.log_prob(actions_t), values[:, i], dist.entropy())
        return out

    def save(self, path: str):
        torch.save(self.net.state_dict(), path)

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path, map_location=self.device))

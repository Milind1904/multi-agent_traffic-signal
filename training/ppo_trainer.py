"""Generic episodic multi-agent PPO trainer. Works with any "agents"
object exposing the IndependentPPOAgents interface (act / value_of /
evaluate / nets / optimizers) -- used for Independent PPO now, and
reusable for the graph-attention / demand-gated agents in Phase 3, which
share the same actor-critic-with-PPO-update shape and differ only in
network architecture (decentralized MLP vs. a GNN communication layer).

Each agent's advantage/loss is computed independently from its own
trajectory -- this is what "independent" training means even when (in
Phase 3) the *network* does communicate: the PPO objective itself has no
notion of other agents' rewards.
"""
import csv
import os
import time

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, agent_ids):
        self.agent_ids = agent_ids
        self.data = {aid: {"obs": [], "actions": [], "log_probs": [], "values": [],
                            "rewards": [], "dones": []} for aid in agent_ids}

    def add(self, obs, actions, log_probs, values, rewards, done):
        for aid in self.agent_ids:
            d = self.data[aid]
            d["obs"].append(obs[aid])
            d["actions"].append(actions[aid])
            d["log_probs"].append(log_probs[aid])
            d["values"].append(values[aid])
            d["rewards"].append(rewards[aid])
            d["dones"].append(done)

    def compute_gae(self, last_values, gamma=0.99, lam=0.95):
        advantages = {}
        for aid in self.agent_ids:
            d = self.data[aid]
            rewards, values, dones = d["rewards"], d["values"], d["dones"]
            n = len(rewards)
            adv = np.zeros(n, dtype=np.float32)
            gae = 0.0
            next_value = last_values[aid]
            for t in reversed(range(n)):
                mask = 0.0 if dones[t] else 1.0
                delta = rewards[t] + gamma * next_value * mask - values[t]
                gae = delta + gamma * lam * mask * gae
                adv[t] = gae
                next_value = values[t]
            advantages[aid] = adv
        return advantages


def ppo_update(agents, buffer: RolloutBuffer, advantages, epochs=4, clip=0.2,
                vf_coef=0.5, ent_coef=0.01, batch_size=64):
    stats = {}
    for aid in buffer.agent_ids:
        d = buffer.data[aid]
        obs = torch.as_tensor(np.array(d["obs"]), dtype=torch.float32, device=agents.device)
        actions = torch.as_tensor(d["actions"], dtype=torch.long, device=agents.device)
        old_log_probs = torch.as_tensor(d["log_probs"], dtype=torch.float32, device=agents.device)
        values_old = torch.as_tensor(d["values"], dtype=torch.float32, device=agents.device)
        adv = torch.as_tensor(advantages[aid], dtype=torch.float32, device=agents.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        returns = adv + values_old

        n = len(d["obs"])
        last_policy_loss = last_value_loss = last_entropy = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                log_probs, values, entropy = agents.evaluate(aid, obs[idx], actions[idx])
                ratio = torch.exp(log_probs - old_log_probs[idx])
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((returns[idx] - values) ** 2).mean()
                entropy_loss = -entropy.mean()
                loss = policy_loss + vf_coef * value_loss + ent_coef * entropy_loss

                agents.optimizers[aid].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agents.nets[aid].parameters(), 0.5)
                agents.optimizers[aid].step()
                last_policy_loss, last_value_loss, last_entropy = (
                    policy_loss.item(), value_loss.item(), entropy.mean().item())
        stats[aid] = {"policy_loss": last_policy_loss, "value_loss": last_value_loss,
                       "entropy": last_entropy}
    return stats


def train(env, agents, episodes: int, log_path: str, save_path: str = None,
          gamma=0.99, lam=0.95, log_every: int = 1):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "wall_s", *[f"reward_{a}" for a in agents.agent_ids], "reward_total"])

    for ep in range(episodes):
        t0 = time.time()
        obs = env.reset()
        buffer = RolloutBuffer(agents.agent_ids)
        episode_rewards = {aid: 0.0 for aid in agents.agent_ids}
        done = False
        while not done:
            actions, log_probs, values = agents.act(obs)
            next_obs, rewards, dones, infos = env.step(actions)
            done = dones["__all__"]
            buffer.add(obs, actions, log_probs, values, rewards, done)
            for aid in agents.agent_ids:
                episode_rewards[aid] += rewards[aid]
            obs = next_obs

        last_values = {aid: agents.value_of(aid, obs[aid]) for aid in agents.agent_ids}
        advantages = buffer.compute_gae(last_values, gamma=gamma, lam=lam)
        ppo_update(agents, buffer, advantages)

        elapsed = time.time() - t0
        total_r = sum(episode_rewards.values())
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ep, round(elapsed, 1),
                              *[round(episode_rewards[a], 1) for a in agents.agent_ids],
                              round(total_r, 1)])
        if ep % log_every == 0:
            print(f"episode {ep:4d}  total_reward={total_r:8.1f}  wall={elapsed:5.1f}s")

    if save_path:
        agents.save(save_path)
    env.close()

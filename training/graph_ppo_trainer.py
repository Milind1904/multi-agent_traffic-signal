"""Episodic PPO training loop for SharedGraphPPOAgents (the CoLight-style
baseline and, with its gate on, Phase 3's demand-gated method). Same GAE
+ clipped-surrogate recipe as training/ppo_trainer.py, but the network
forward pass is joint across all agents (needed for attention), so the
update is one batched pass over the whole episode rather than a
per-agent loop.
"""
import os
import time

import numpy as np
import torch

from training.ppo_trainer import RolloutBuffer


def joint_ppo_update(agents, buffer: RolloutBuffer, advantages, epochs=4, clip=0.2,
                      vf_coef=0.5, ent_coef=0.01, batch_size=64):
    n = len(buffer.data[agents.agent_ids[0]]["obs"])
    obs_batch = {aid: np.array(buffer.data[aid]["obs"]) for aid in agents.agent_ids}
    actions_batch = {aid: np.array(buffer.data[aid]["actions"]) for aid in agents.agent_ids}
    old_log_probs = {
        aid: torch.as_tensor(buffer.data[aid]["log_probs"], dtype=torch.float32, device=agents.device)
        for aid in agents.agent_ids
    }
    values_old = {
        aid: torch.as_tensor(buffer.data[aid]["values"], dtype=torch.float32, device=agents.device)
        for aid in agents.agent_ids
    }
    adv = {}
    returns = {}
    for aid in agents.agent_ids:
        a = torch.as_tensor(advantages[aid], dtype=torch.float32, device=agents.device)
        adv[aid] = (a - a.mean()) / (a.std() + 1e-8)
        returns[aid] = adv[aid] + values_old[aid]

    last_stats = {}
    for _ in range(epochs):
        perm = np.random.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            ob = {aid: obs_batch[aid][idx] for aid in agents.agent_ids}
            ac = {aid: actions_batch[aid][idx] for aid in agents.agent_ids}
            out = agents.evaluate_joint(ob, ac)

            total_loss = 0.0
            for aid in agents.agent_ids:
                log_probs, values, entropy = out[aid]
                idx_t = torch.as_tensor(idx, dtype=torch.long)
                ratio = torch.exp(log_probs - old_log_probs[aid][idx_t])
                a_i = adv[aid][idx_t]
                surr1 = ratio * a_i
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a_i
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((returns[aid][idx_t] - values) ** 2).mean()
                entropy_loss = -entropy.mean()
                total_loss = total_loss + policy_loss + vf_coef * value_loss + ent_coef * entropy_loss
                last_stats[aid] = {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
                                    "entropy": entropy.mean().item()}

            agents.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(agents.net.parameters(), 0.5)
            agents.optimizer.step()
    return last_stats


def train(env, agents, episodes: int, log_path: str, save_path: str = None,
          gamma=0.99, lam=0.95, log_every: int = 1):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        header = ["episode", "wall_s", *[f"reward_{a}" for a in agents.agent_ids], "reward_total"]
        f.write(",".join(header) + "\n")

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

        last_values = agents.value_of_all(obs)
        advantages = buffer.compute_gae(last_values, gamma=gamma, lam=lam)
        joint_ppo_update(agents, buffer, advantages)

        elapsed = time.time() - t0
        total_r = sum(episode_rewards.values())
        with open(log_path, "a") as f:
            row = [ep, round(elapsed, 1), *[round(episode_rewards[a], 1) for a in agents.agent_ids],
                   round(total_r, 1)]
            f.write(",".join(str(x) for x in row) + "\n")
        if ep % log_every == 0:
            print(f"episode {ep:4d}  total_reward={total_r:8.1f}  wall={elapsed:5.1f}s")

    if save_path:
        agents.save(save_path)
    env.close()

"""DQN-style training loop for VDNAgents: epsilon-greedy rollout into a
replay buffer, one or more gradient updates per environment step, and a
periodic target-network sync. Structurally different from ppo_trainer.py
because VDN is value-based/off-policy, not policy-gradient/on-policy.
"""
import os
import time

import numpy as np


def train(env, agents, episodes: int, log_path: str, save_path: str = None,
           epsilon_start: float = 1.0, epsilon_end: float = 0.05,
           epsilon_decay_episodes: int = 200, batch_size: int = 64,
           updates_per_step: int = 1, target_sync_every: int = 10):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    header = ["episode", "wall_s", "epsilon", "avg_loss",
              *[f"reward_{a}" for a in agents.agent_ids], "reward_total"]
    with open(log_path, "w") as f:
        f.write(",".join(header) + "\n")

    for ep in range(episodes):
        t0 = time.time()
        epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * ep / epsilon_decay_episodes)
        obs = env.reset()
        episode_rewards = {aid: 0.0 for aid in agents.agent_ids}
        losses = []
        done = False
        while not done:
            actions = agents.act(obs, epsilon=epsilon)
            next_obs, rewards, dones, infos = env.step(actions)
            done = dones["__all__"]
            agents.store(obs, actions, rewards, next_obs, done)
            for aid in agents.agent_ids:
                episode_rewards[aid] += rewards[aid]
            for _ in range(updates_per_step):
                loss = agents.update(batch_size)
                if loss is not None:
                    losses.append(loss)
            obs = next_obs

        if ep % target_sync_every == 0:
            agents.sync_target()

        elapsed = time.time() - t0
        total_r = sum(episode_rewards.values())
        avg_loss = float(np.mean(losses)) if losses else 0.0
        row = [ep, round(elapsed, 1), round(epsilon, 3), round(avg_loss, 4),
               *[round(episode_rewards[a], 1) for a in agents.agent_ids], round(total_r, 1)]
        with open(log_path, "a") as f:
            f.write(",".join(str(x) for x in row) + "\n")
        print(f"episode {ep:4d}  eps={epsilon:.2f}  loss={avg_loss:.3f}  "
              f"total_reward={total_r:8.1f}  wall={elapsed:5.1f}s")

    if save_path:
        agents.save(save_path)
    env.close()

"""Phase 1 sanity check: drive TrafficMARLEnv with random actions for a
couple of minutes of simulated time and print per-agent obs/reward shapes.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.sumo_env import TrafficMARLEnv  # noqa: E402


def main():
    env = TrafficMARLEnv(
        net_file="simulation/network/indiranagar.net.xml",
        route_file="simulation/demand/normal_day.rou.xml",
        delta_time=5,
        num_seconds=120,
    )
    obs = env.reset()
    print("Agents:", list(obs.keys()))
    for agent_id, o in obs.items():
        sig = env.signals[agent_id]
        print(f"  {agent_id}: obs_dim={o.shape[0]} num_actions={sig.num_actions}")

    total_rewards = {a: 0.0 for a in obs}
    done = False
    steps = 0
    while not done:
        actions = {a: random.randrange(env.signals[a].num_actions) for a in obs}
        obs, rewards, dones, infos = env.step(actions)
        for a, r in rewards.items():
            total_rewards[a] += r
        done = dones["__all__"]
        steps += 1

    print(f"Ran {steps} control steps ({steps * env.delta_time}s simulated)")
    for a, r in total_rewards.items():
        print(f"  {a}: cumulative reward = {r:.1f}")
    env.close()


if __name__ == "__main__":
    main()

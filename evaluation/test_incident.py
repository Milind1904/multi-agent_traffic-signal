"""Phase 1 sanity check: run the incident-day demand + road closure through
TrafficMARLEnv with random actions, confirming closures apply/lift cleanly
and the episode completes without errors.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.sumo_env import TrafficMARLEnv  # noqa: E402


def main():
    incident_cfg = json.load(open("simulation/demand/incident_day.json"))
    env = TrafficMARLEnv(
        net_file="simulation/network/indiranagar.net.xml",
        route_file=incident_cfg["route_file"],
        delta_time=5,
        num_seconds=1800,
        closures=incident_cfg["closures"],
    )
    obs = env.reset()
    total_rewards = {a: 0.0 for a in obs}
    done = False
    while not done:
        actions = {a: random.randrange(env.signals[a].num_actions) for a in obs}
        obs, rewards, dones, infos = env.step(actions)
        for a, r in rewards.items():
            total_rewards[a] += r
        done = dones["__all__"]

    print("Incident-day run completed.")
    for a, r in total_rewards.items():
        print(f"  {a}: cumulative reward = {r:.1f}")
    env.close()


if __name__ == "__main__":
    main()

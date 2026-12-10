"""Run one deterministic episode of a given method through TrafficMARLEnv
and report the Section-2.4 metrics. Usage:

    .venv\\Scripts\\python evaluation\\run_policy.py --method fixed_time
    .venv\\Scripts\\python evaluation\\run_policy.py --method independent_ppo --checkpoint training/logs/independent_ppo_normal_day.pt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.sumo_env import TrafficMARLEnv  # noqa: E402
from agents.fixed_time import FixedTimeAgents  # noqa: E402
from agents.independent_ppo import IndependentPPOAgents  # noqa: E402
from agents.vdn_qmix import VDNAgents  # noqa: E402
from agents.graph_attention import SharedGraphPPOAgents, build_adjacency  # noqa: E402
from evaluation.metrics import print_summary  # noqa: E402


def build_env(demand: str, delta_time: int, num_seconds: int, sumo_seed: str):
    net_file = "simulation/network/indiranagar.net.xml"
    if demand == "normal_day":
        route_file = "simulation/demand/normal_day.rou.xml"
        closures = None
    else:
        cfg = json.load(open("simulation/demand/incident_day.json"))
        route_file = cfg["route_file"]
        closures = cfg["closures"]
    return TrafficMARLEnv(net_file=net_file, route_file=route_file, delta_time=delta_time,
                           num_seconds=num_seconds, closures=closures, sumo_seed=sumo_seed)


def build_policy(method: str, env, obs: dict, checkpoint: str = None, comm_k: int = 2):
    """Construct and (optionally) load the policy for `method` against an
    already-`reset()` env/obs, shared by the CLI runner and the backend's
    simulation worker so the two never drift out of sync."""
    num_actions = {aid: env.signals[aid].num_actions for aid in obs}
    if method == "fixed_time":
        return FixedTimeAgents(num_actions)
    if method == "independent_ppo":
        obs_dims = {aid: o.shape[0] for aid, o in obs.items()}
        policy = IndependentPPOAgents(obs_dims, num_actions)
        if checkpoint:
            policy.load(checkpoint)
        return policy
    if method == "vdn":
        obs_dims = {aid: o.shape[0] for aid, o in obs.items()}
        policy = VDNAgents(obs_dims, num_actions)
        if checkpoint:
            policy.load(checkpoint)
        return policy
    obs_dims = {aid: o.shape[0] for aid, o in obs.items()}
    adjacency = build_adjacency(env.net, list(obs.keys()), k=comm_k)
    use_gate = method == "demand_gated_gnn"
    policy = SharedGraphPPOAgents(obs_dims, num_actions, adjacency, use_demand_gate=use_gate)
    if checkpoint:
        policy.load(checkpoint)
    return policy


def act(method: str, policy, obs: dict, sim_time: float = 0.0):
    """Deterministic/greedy action selection, uniform across methods."""
    if method == "fixed_time":
        return policy.act(obs, sim_time)
    if method == "vdn":
        return policy.act(obs, epsilon=0.0)
    actions, _, _ = policy.act(obs, deterministic=True)
    return actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True,
                         choices=["fixed_time", "independent_ppo", "vdn", "graph_attention", "demand_gated_gnn"])
    parser.add_argument("--demand", default="normal_day", choices=["normal_day", "incident_day"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--num-seconds", type=int, default=1800)
    parser.add_argument("--seed", default="42")
    parser.add_argument("--comm-k", type=int, default=2,
                         help="neighbor communication range (k-NN by centroid distance) for graph_attention/demand_gated_gnn")
    args = parser.parse_args()

    env = build_env(args.demand, args.delta_time, args.num_seconds, args.seed)
    obs = env.reset()
    policy = build_policy(args.method, env, obs, args.checkpoint, args.comm_k)

    done = False
    total_reward = 0.0
    while not done:
        actions = act(args.method, policy, obs, env._sim_time)
        obs, rewards, dones, infos = env.step(actions)
        total_reward += sum(rewards.values())
        done = dones["__all__"]

    label = f"{args.method} on {args.demand}"
    print_summary(label, env.metrics_summary())
    print(f"  Total reward:             {total_reward:.1f}")
    env.close()


if __name__ == "__main__":
    main()

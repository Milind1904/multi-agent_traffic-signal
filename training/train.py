"""Training entry point. Usage:

    .venv\\Scripts\\python training\\train.py --method independent_ppo --episodes 50
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.sumo_env import TrafficMARLEnv  # noqa: E402
from agents.independent_ppo import IndependentPPOAgents  # noqa: E402
from agents.vdn_qmix import VDNAgents  # noqa: E402
from agents.graph_attention import SharedGraphPPOAgents, build_adjacency  # noqa: E402
from training.ppo_trainer import train as train_ppo  # noqa: E402
from training.vdn_trainer import train as train_vdn  # noqa: E402
from training.graph_ppo_trainer import train as train_graph  # noqa: E402


def build_env(demand: str, delta_time: int, num_seconds: int, sumo_seed: str = "42"):
    net_file = "simulation/network/indiranagar.net.xml"
    if demand == "normal_day":
        route_file = "simulation/demand/normal_day.rou.xml"
        closures = None
    elif demand == "incident_day":
        cfg = json.load(open("simulation/demand/incident_day.json"))
        route_file = cfg["route_file"]
        closures = cfg["closures"]
    else:
        raise ValueError(demand)
    return TrafficMARLEnv(net_file=net_file, route_file=route_file, delta_time=delta_time,
                           num_seconds=num_seconds, closures=closures, sumo_seed=sumo_seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="independent_ppo",
                         choices=["independent_ppo", "vdn", "graph_attention", "demand_gated_gnn"])
    parser.add_argument("--demand", default="normal_day", choices=["normal_day", "incident_day"])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--num-seconds", type=int, default=1800)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", default="42")
    parser.add_argument("--comm-k", type=int, default=2,
                         help="neighbor communication range (k-NN by centroid distance) for graph_attention/demand_gated_gnn")
    args = parser.parse_args()

    run_name = args.run_name or f"{args.method}_{args.demand}"
    env = build_env(args.demand, args.delta_time, args.num_seconds, sumo_seed=args.seed)
    obs = env.reset()
    obs_dims = {aid: o.shape[0] for aid, o in obs.items()}
    num_actions = {aid: env.signals[aid].num_actions for aid in obs}

    log_path = f"training/logs/{run_name}.csv"
    save_path = f"training/logs/{run_name}.pt"
    if args.method == "independent_ppo":
        agents = IndependentPPOAgents(obs_dims, num_actions)
        train_ppo(env, agents, episodes=args.episodes, log_path=log_path, save_path=save_path)
    elif args.method == "vdn":
        agents = VDNAgents(obs_dims, num_actions)
        train_vdn(env, agents, episodes=args.episodes, log_path=log_path, save_path=save_path)
    else:
        use_gate = args.method == "demand_gated_gnn"
        adjacency = build_adjacency(env.net, list(obs.keys()), k=args.comm_k)
        agents = SharedGraphPPOAgents(obs_dims, num_actions, adjacency, use_demand_gate=use_gate)
        train_graph(env, agents, episodes=args.episodes, log_path=log_path, save_path=save_path)
    print(f"Done. Logs: {log_path}  Checkpoint: {save_path}")


if __name__ == "__main__":
    main()

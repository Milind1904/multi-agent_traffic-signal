"""Subprocess worker: runs ONE simulation end-to-end and streams its state
as newline-delimited JSON on stdout.

Each simulation gets its own OS process (not a thread) because the
`traci` module is a process-global singleton connection to one SUMO
instance -- running several simulations concurrently inside one Python
process would mean they share that single connection and clobber each
other's state. One process per run sidesteps that entirely and matches
how `evaluation/run_policy.py` already uses the env.

Line protocol (one JSON object per line):
  {"type": "tick", "step": int, "sim_time": float,
   "vehicles": [{"id": str, "x": float, "y": float}, ...],
   "signals": {agent_id: {"phase": str, "green_idx": int}},
   "queues": {agent_id: float}, "reward_total": float}
  {"type": "done", "metrics": {...}, "total_reward": float}
  {"type": "error", "message": str}

A graceful stop is requested by SimulationManager.stop() writing one
line to this process's stdin (NOT an OS signal: an early attempt sent
CTRL_BREAK_EVENT/SIGTERM to the whole process group, which also hit the
child SUMO process -- SUMO doesn't handle that gracefully and the
connection dies mid-`simulationStep()`, before the Python-level stop
check ever runs). A background thread blocks on reading stdin and
flips a flag the main loop checks once per env.step(); the worker then
closes the env itself and emits a normal "done" line.
"""
import argparse
import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from evaluation.run_policy import build_env, build_policy, act  # noqa: E402

_stop_requested = False


def _watch_stdin_for_stop():
    global _stop_requested
    for _ in sys.stdin:
        _stop_requested = True
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--demand", default="normal_day")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--num-seconds", type=int, default=1800)
    parser.add_argument("--seed", default="42")
    parser.add_argument("--comm-k", type=int, default=2)
    args = parser.parse_args()

    threading.Thread(target=_watch_stdin_for_stop, daemon=True).start()

    def emit(obj):
        print(json.dumps(obj), flush=True)

    try:
        env = build_env(args.demand, args.delta_time, args.num_seconds, args.seed)
        obs = env.reset()
        policy = build_policy(args.method, env, obs, args.checkpoint, args.comm_k)
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "message": f"startup failed: {exc}"})
        return

    import traci  # noqa: E402  (same process as the active connection env.reset() opened)

    step = 0
    total_reward = 0.0
    done = False
    try:
        while not done and not _stop_requested:
            actions = act(args.method, policy, obs, env._sim_time)
            obs, rewards, dones, infos = env.step(actions)
            total_reward += sum(rewards.values())
            done = dones["__all__"]
            step += 1

            vehicles = [
                {"id": vid, "x": round(x, 1), "y": round(y, 1)}
                for vid, (x, y) in (
                    (vid, traci.vehicle.getPosition(vid)) for vid in traci.vehicle.getIDList()
                )
            ]
            queues = env.incoming_halts()
            signals = {
                aid: {"phase": sig.current_state, "green_idx": sig.current_green_idx}
                for aid, sig in env.signals.items()
            }
            emit({
                "type": "tick",
                "step": step,
                "sim_time": env._sim_time,
                "vehicles": vehicles,
                "signals": signals,
                "queues": queues,
                "reward_total": round(sum(rewards.values()), 2),
            })

        metrics = env.metrics_summary()
        env.close()
        emit({"type": "done", "metrics": metrics, "total_reward": round(total_reward, 1),
              "stopped_early": _stop_requested})
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "message": str(exc)})
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()

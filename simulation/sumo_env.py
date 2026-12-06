"""Multi-agent, Gym-style wrapper around a SUMO/TraCI simulation.

One agent per signalized intersection (a subset of the network's traffic
lights -- see `simulation/network/controlled_agents.json`: only
intersections with a genuine multi-phase program are given an agent,
since the rest have nothing to decide).

Interface (intentionally PettingZoo/RLlib-"parallel env" shaped, since a
plain single-agent `gymnasium.Env` has no way to express one agent per
intersection):

    env = TrafficMARLEnv(net_file, route_file, agent_ids)
    obs = env.reset()                    # dict[agent_id -> np.ndarray]
    obs, rewards, dones, infos = env.step(actions)  # actions: dict[agent_id -> int]
    env.close()

Each agent's action is the index of the green phase it wants active next
(see TrafficSignal.num_actions). Switching phases is handled internally
with a mandatory yellow-clearance transition and a minimum green time;
an action that arrives mid-transition, or before min_green has elapsed,
is ignored (the agent is effectively still "extending").
"""
import json
import os
import sys

import numpy as np

SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    venv_sumo = os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages", "sumo")
    if os.path.isdir(venv_sumo):
        SUMO_HOME = os.path.abspath(venv_sumo)
        os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))

import sumolib  # noqa: E402
import traci  # noqa: E402
from traci.constants import LAST_STEP_VEHICLE_HALTING_NUMBER as HALTING  # noqa: E402

VEHICLE_LENGTH_M = 7.0  # ~5m car + 2m gap, for a rough per-lane capacity estimate
MIN_GREEN_S = 10
MAX_GREEN_S = 60
MAX_RED_S = 90  # hard cap: no direction may go unserved longer than this,
                # regardless of what any agent requests -- standard
                # real-world phase-failure prevention, and a structural fix
                # for the starvation pathology observed in Phase 2's
                # baselines (see docs/PROJECT_PLAN.md decision log)
SWITCH_PENALTY = 1.0
FAIRNESS_COEF = 0.0  # tried at 2.0 to shrink the demand-gate's
                     # fairness/closure-queue trade-off (see decision
                     # log, 2026-12-07); made both methods worse on
                     # every metric instead, so reverted to off. Left
                     # here, not deleted, in case a much smaller/
                     # per-agent version is worth retrying later.


def _is_yellow(state: str) -> bool:
    return "y" in state.lower()


class TrafficSignal:
    """Static structure (phases, controlled lanes) + runtime state for one
    agent's intersection, derived from the net file via sumolib."""

    def __init__(self, net: "sumolib.net.Net", tls_id: str):
        self.id = tls_id
        tls = net.getTLS(tls_id)
        program = next(iter(tls.getPrograms().values()))
        phases = program.getPhases()
        states = [p.state for p in phases]

        connections = sorted(tls.getConnections(), key=lambda c: c[2])
        self.in_lanes = [c[0].getID() for c in connections]
        self.out_lanes = [c[1].getID() for c in connections]
        self.unique_in_lanes = sorted(set(self.in_lanes))
        self.unique_out_lanes = sorted(set(self.out_lanes))
        self.lane_capacity = {
            lane_id: max(1.0, net.getLane(lane_id).getLength() / VEHICLE_LENGTH_M)
            for lane_id in set(self.unique_in_lanes) | set(self.unique_out_lanes)
        }

        self.green_phases = []
        self.yellow_for_green = {}
        n = len(states)
        for i, s in enumerate(states):
            if not _is_yellow(s):
                nxt = states[(i + 1) % n]
                self.yellow_for_green[s] = nxt if _is_yellow(nxt) else None
                self.green_phases.append(s)
        self.num_actions = len(self.green_phases)
        default_yellow_durations = [p.duration for p in phases if _is_yellow(p.state)]
        self.yellow_duration = default_yellow_durations[0] if default_yellow_durations else 3.0

        self.current_green_idx = 0
        self.time_in_phase = 0.0
        self.pending_target_idx = None
        self.yellow_remaining = 0.0
        self.just_switched = False
        self.since_served = [0.0] * self.num_actions

    @property
    def current_state(self) -> str:
        return self.green_phases[self.current_green_idx]

    def request(self, action: int):
        """Record the agent's desired green phase; takes effect once any
        current transition finishes and min green has elapsed. The agent's
        own requested action is what gets logged/trained on even if a
        safety override below changes what the signal actually does --
        a well-behaved policy simply never triggers the override."""
        action = int(action) % self.num_actions
        self.just_switched = False
        if self.pending_target_idx is not None:
            return  # already mid-transition, ignore new requests

        override = None
        for idx, since in enumerate(self.since_served):
            if idx != self.current_green_idx and since >= MAX_RED_S:
                override = idx
                break
        if override is None and self.time_in_phase >= MAX_GREEN_S:
            override = action if action != self.current_green_idx else (
                (self.current_green_idx + 1) % self.num_actions)

        target = override if override is not None else action
        if target != self.current_green_idx and self.time_in_phase >= MIN_GREEN_S:
            yellow_state = self.yellow_for_green.get(self.current_state)
            self.pending_target_idx = target
            self.yellow_remaining = self.yellow_duration if yellow_state else 0.0
            self.just_switched = True

    def tick(self, seconds: float = 1.0):
        """Advance this signal's internal clock by one simulated second and
        push the resulting state to TraCI."""
        if self.pending_target_idx is not None:
            yellow_state = self.yellow_for_green.get(self.current_state)
            if self.yellow_remaining > 0 and yellow_state:
                traci.trafficlight.setRedYellowGreenState(self.id, yellow_state)
                self.yellow_remaining -= seconds
                return
            self.current_green_idx = self.pending_target_idx
            self.pending_target_idx = None
            self.time_in_phase = 0.0
        traci.trafficlight.setRedYellowGreenState(self.id, self.current_state)
        self.time_in_phase += seconds
        for idx in range(self.num_actions):
            self.since_served[idx] = 0.0 if idx == self.current_green_idx else self.since_served[idx] + seconds


class TrafficMARLEnv:
    def __init__(self, net_file: str, route_file: str, agent_ids=None,
                 delta_time: int = 5, num_seconds: int = 1800, use_gui: bool = False,
                 sumo_seed: str = "random", closures=None):
        """`closures`: optional list of {"edge_id", "start_s", "end_s"} dicts
        -- each edge is disallowed to passenger vehicles during its window
        and reopened afterward, to simulate an incident (road closure)."""
        self.net_file = net_file
        self.route_file = route_file
        self.delta_time = delta_time
        self.num_seconds = num_seconds
        self.use_gui = use_gui
        self.sumo_seed = sumo_seed
        self.closures = closures or []
        self._closure_state = {}  # edge_id -> bool (currently closed)

        self.net = sumolib.net.readNet(net_file, withPrograms=True)
        if agent_ids is None:
            controlled_path = os.path.join(os.path.dirname(net_file), "controlled_agents.json")
            with open(controlled_path) as f:
                agent_ids = json.load(f)["agents"]
        self.agent_ids = list(agent_ids)
        self.signals = {tls_id: TrafficSignal(self.net, tls_id) for tls_id in self.agent_ids}

        self._sim_time = 0.0
        self._started = False

    def _sumo_cmd(self):
        binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_bin = os.path.join(SUMO_HOME, "bin", f"{binary}.exe")
        cmd = [
            sumo_bin, "-n", self.net_file, "-r", self.route_file,
            "--no-step-log", "true", "--seed" if self.sumo_seed != "random" else "--random",
            self.sumo_seed if self.sumo_seed != "random" else "true",
        ]
        if self.closures:
            # Let vehicles replan around a closed edge instead of SUMO
            # fatally erroring when a planned route is cut off.
            cmd += [
                "--device.rerouting.probability", "1.0",
                "--device.rerouting.period", "30",
                "--ignore-route-errors", "true",
            ]
        return cmd

    def reset(self):
        if self._started:
            traci.close()
        traci.start(self._sumo_cmd())
        self._started = True
        self._sim_time = 0.0

        all_lanes = set()
        for sig in self.signals.values():
            all_lanes |= set(sig.unique_in_lanes) | set(sig.unique_out_lanes)
        for lane_id in all_lanes:
            traci.lane.subscribe(lane_id, [HALTING])

        for sig in self.signals.values():
            sig.current_green_idx = 0
            sig.time_in_phase = 0.0
            sig.pending_target_idx = None
            sig.yellow_remaining = 0.0
            sig.since_served = [0.0] * sig.num_actions
            traci.trafficlight.setRedYellowGreenState(sig.id, sig.current_state)

        self._closure_state = {c["edge_id"]: False for c in self.closures}

        self._depart_times = {}
        self.travel_times = []
        self.per_agent_halting_history = {aid: [] for aid in self.agent_ids}

        return self._observe()

    def _apply_closures(self):
        for c in self.closures:
            should_be_closed = c["start_s"] <= self._sim_time < c["end_s"]
            was_closed = self._closure_state[c["edge_id"]]
            if should_be_closed and not was_closed:
                traci.edge.setDisallowed(c["edge_id"], ["passenger"])
                self._closure_state[c["edge_id"]] = True
            elif was_closed and not should_be_closed:
                traci.edge.setAllowed(c["edge_id"], ["all"])
                self._closure_state[c["edge_id"]] = False

    def step(self, actions: dict):
        for agent_id, action in actions.items():
            self.signals[agent_id].request(action)

        for _ in range(self.delta_time):
            for sig in self.signals.values():
                sig.tick(1.0)
            self._apply_closures()
            traci.simulationStep()
            self._sim_time += 1.0
            self._track_metrics()

        obs = self._observe()
        rewards = self._rewards()
        done = self._sim_time >= self.num_seconds or traci.simulation.getMinExpectedNumber() <= 0
        dones = {agent_id: done for agent_id in self.agent_ids}
        dones["__all__"] = done
        infos = {agent_id: {} for agent_id in self.agent_ids}
        return obs, rewards, dones, infos

    def _track_metrics(self):
        t = traci.simulation.getTime()
        for veh_id in traci.simulation.getDepartedIDList():
            self._depart_times[veh_id] = t
        for veh_id in traci.simulation.getArrivedIDList():
            if veh_id in self._depart_times:
                self.travel_times.append(t - self._depart_times.pop(veh_id))
        halts = self.incoming_halts()
        for aid, v in halts.items():
            self.per_agent_halting_history[aid].append(v)

    def metrics_summary(self):
        import numpy as np
        avg_travel_time = float(np.mean(self.travel_times)) if self.travel_times else float("nan")
        per_agent_avg_queue = {
            aid: float(np.mean(v)) if v else 0.0 for aid, v in self.per_agent_halting_history.items()
        }
        avg_queue = float(np.mean(list(per_agent_avg_queue.values())))
        fairness_variance = float(np.var(list(per_agent_avg_queue.values())))
        throughput = len(self.travel_times) / max(self._sim_time, 1.0)
        return {
            "avg_travel_time_s": avg_travel_time,
            "avg_queue_length": avg_queue,
            "throughput_veh_per_s": throughput,
            "fairness_variance": fairness_variance,
            "vehicles_completed": len(self.travel_times),
            "per_agent_avg_queue": per_agent_avg_queue,
        }

    def _lane_halts(self):
        results = traci.lane.getAllSubscriptionResults()
        return {lane_id: res.get(HALTING, 0) for lane_id, res in results.items()}

    def incoming_halts(self):
        """Per-agent sum of halting vehicles on its incoming lanes right now
        -- for metrics/logging, independent of the reward calculation."""
        halts = self._lane_halts()
        return {
            aid: sum(halts.get(l, 0) for l in sig.unique_in_lanes)
            for aid, sig in self.signals.items()
        }

    def _observe(self):
        halts = self._lane_halts()
        obs = {}
        for agent_id, sig in self.signals.items():
            queue = np.array(
                [halts.get(l, 0) / sig.lane_capacity[l] for l in sig.unique_in_lanes],
                dtype=np.float32,
            )
            phase_onehot = np.zeros(sig.num_actions, dtype=np.float32)
            phase_onehot[sig.current_green_idx] = 1.0
            time_frac = np.array([min(sig.time_in_phase / MAX_GREEN_S, 1.0)], dtype=np.float32)
            obs[agent_id] = np.concatenate([queue, phase_onehot, time_frac])
        return obs

    def _rewards(self):
        halts = self._lane_halts()
        pressures = {}
        incoming_loads = []
        for agent_id, sig in self.signals.items():
            incoming = sum(halts.get(l, 0) for l in sig.unique_in_lanes)
            outgoing = sum(halts.get(l, 0) for l in sig.unique_out_lanes)
            pressures[agent_id] = -(incoming - outgoing)
            incoming_loads.append(incoming)

        fairness_penalty = FAIRNESS_COEF * float(np.var(incoming_loads)) if incoming_loads else 0.0

        rewards = {}
        for agent_id, sig in self.signals.items():
            switch_penalty = SWITCH_PENALTY if sig.just_switched else 0.0
            rewards[agent_id] = float(pressures[agent_id]) - switch_penalty - fairness_penalty
        return rewards

    def close(self):
        if self._started:
            traci.close()
            self._started = False

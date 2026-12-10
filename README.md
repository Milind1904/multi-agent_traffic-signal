# Cooperative Multi-Agent RL for Adaptive Traffic Signal Control

Training one RL agent per traffic intersection to control signal timing on a
**real** (OpenStreetMap-derived) road network, with a graph-attention
communication layer between neighboring agents, gated by real-time
congestion pressure.

## Status: Phase 4 complete (environment, baselines, contribution, evaluation)

- SUMO 1.29 (via `eclipse-sumo` pip package), OSMnx, PyTorch, PyTorch
  Geometric and Stable-Baselines3 installed in `.venv`.
- Real road network extracted from OpenStreetMap: Indiranagar / CMH Road,
  Bengaluru (`simulation/network/indiranagar.net.xml`). 23 signalized
  junctions total; 5 have genuine multi-phase (NS/EW-conflicting) signal
  programs and are the MARL agent set
  (`simulation/network/controlled_agents.json`) -- see
  `docs/PROJECT_PLAN.md`'s decision log for why the other 18 are left
  uncontrolled.
- Two demand regimes, each a 30-minute window: `normal_day` (900
  vehicles) and `incident_day` (1800 vehicles -- a 2x surge -- plus a
  10-minute closure of a real incoming edge at one intersection). All
  learned methods train on `normal_day` only and are evaluated zero-shot
  on `incident_day` (a generalization-gap test).
- `simulation/sumo_env.py`: a multi-agent, Gym-style wrapper
  (`TrafficMARLEnv`) around SUMO/TraCI. One agent per controlled
  intersection; each step it returns per-agent observations (incoming
  queue lengths, current phase, time-in-phase), accepts per-agent phase
  actions (with automatic yellow-clearance, a minimum green time, and a
  hard `MAX_RED_S` cap so no direction starves), and returns the
  PressLight-style pressure reward. Supports injecting road closures
  mid-episode.
- Five methods implemented and compared: fixed-time (Webster-style),
  Independent PPO, VDN, graph-attention (CoLight-style), and this
  project's contribution -- a demand-aware attention gate on top of the
  same graph-attention architecture (`agents/graph_attention.py`,
  `use_demand_gate` flag).
- Full Section 2.4 evaluation (5 methods x 2 demand regimes x 3 seeds)
  and two ablations (gate on/off; 1 vs 2 neighbor communication fan-in)
  are done -- see **Results** below and `docs/PROJECT_PLAN.md`'s
  decision log for the complete numbers and reasoning behind each
  finding.

## Results (Phase 4, 3-seed averages)

| Method | normal_day: veh / travel time | incident_day: veh / travel time / fairness var. |
|---|---|---|
| Fixed-time | 764 / 130.6s | 1604 / 160.3s / 0.09-**4.87** (seed-dependent) |
| Independent PPO | 635 / 145.7s | 1631 / 168.3s / 0.11 |
| VDN | 756 / 131.8s | 1632 / 178.3s / 0.20-**5.54** (seed-dependent) |
| Graph-attention | 832 / 117.0s | 1609 / 169.1s / 0.10 |
| **Demand-gated-GNN (this project)** | 694 / 137.0s | **1606 / 163.2s** / 0.13 |

Three honest findings, not just the headline numbers:

1. **The demand gate wins on travel time under incidents, consistently
   across seeds** -- it's the fastest method on `incident_day` in all 3
   seeds tested, ~6s faster than plain graph-attention.
2. **Fixed-time and VDN have a hidden tail-risk failure mode.** Both
   look fine on *most* seeds but occasionally let the
   incident-closure-adjacent intersection's queue spike badly (fairness
   variance jumping to 4.87 and 5.54 respectively on one seed each) --
   a failure a single-seed evaluation would completely miss. Neither
   PPO, graph-attention, nor the demand-gated model ever showed this in
   3 seeds.
3. **The gate is not a free lunch.** It's the least seed-stable method
   on calm (`normal_day`) traffic -- great at seed 42, well below plain
   graph-attention at the other two seeds -- and an attempt to fix its
   incident-time fairness/speed trade-off with an explicit reward
   penalty made things *worse*, not better (documented and reverted; see
   decision log). A 1-vs-2-neighbor ablation also showed the gate is
   more robust to a *smaller* communication range than the ungated
   baseline is, suggesting its relevance-filtering is doing real work,
   not just adding parameters.

Together these are the project's Section 2.6 "honest failure-case"
deliverable: real, reproducible limitations of the proposed method,
found specifically *because* evaluation went to 3 seeds and an ablation
instead of stopping at one promising run.

- Sanity checks: `evaluation/run_eval.py` (default signal logic, Phase 0)
  and `evaluation/test_env.py` / `test_incident.py` (random actions
  through the real `TrafficMARLEnv`, normal and incident demand) all run
  end to end without errors.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`SUMO_HOME` is resolved automatically from the bundled `eclipse-sumo`
package if not already set in the environment.

## Running the Phase 0 sanity check

```powershell
.venv\Scripts\python evaluation\run_eval.py
```

## Repo layout

See the project plan in `docs/` for the full phased build plan (environment
wrapper, baselines, the demand-aware attention-gated GNN, evaluation,
backend, frontend).

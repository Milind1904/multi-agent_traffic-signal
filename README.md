# Cooperative Multi-Agent RL for Adaptive Traffic Signal Control

Training one RL agent per traffic intersection to control signal timing on a
**real** (OpenStreetMap-derived) road network, with a graph-attention
communication layer between neighboring agents, gated by real-time
congestion pressure.

## Status: Phase 1 complete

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
  10-minute closure of a real incoming edge at one intersection).
- `simulation/sumo_env.py`: a multi-agent, Gym-style wrapper
  (`TrafficMARLEnv`) around SUMO/TraCI. One agent per controlled
  intersection; each step it returns per-agent observations (incoming
  queue lengths, current phase, time-in-phase), accepts per-agent phase
  actions (with automatic yellow-clearance and a minimum green time),
  and returns the PressLight-style pressure reward. Supports injecting
  road closures mid-episode.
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

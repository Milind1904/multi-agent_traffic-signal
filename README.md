# Cooperative Multi-Agent RL for Adaptive Traffic Signal Control

Training one RL agent per traffic intersection to control signal timing on a
**real** (OpenStreetMap-derived) road network, with a graph-attention
communication layer between neighboring agents, gated by real-time
congestion pressure.

## Status: Phase 0 complete

- SUMO 1.29 (via `eclipse-sumo` pip package), OSMnx, PyTorch, PyTorch
  Geometric and Stable-Baselines3 installed in `.venv`.
- Real road network extracted from OpenStreetMap: a sub-district of
  Indiranagar, Bengaluru (`simulation/network/indiranagar.net.xml`),
  18 signalized intersections, 286 junctions total.
- 30-minute random demand generated (`simulation/demand/normal_day.rou.xml`,
  900 vehicles).
- Sanity check (`evaluation/run_eval.py`) steps the network through SUMO via
  TraCI with its default (actuated) signal logic and reports network-wide
  queue/throughput stats, confirming the full pipeline works end to end.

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

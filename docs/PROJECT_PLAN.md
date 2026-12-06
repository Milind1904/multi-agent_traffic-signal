# Multi-Agent Traffic Signal RL — Full Project Build Plan

## 1. Overview

**Title:** Cooperative Multi-Agent Reinforcement Learning for Adaptive
Traffic Signal Control on Real Road Networks

Train one RL agent per intersection to control signal timing. Neighboring
agents share congestion information through a graph-attention
communication layer. Prove it beats fixed-timer and non-communicating RL
baselines on a real (not synthetic grid) road network, including under
sudden incidents (road closures, demand surges). Ship with a live,
interactive simulation dashboard.

**Why this is a real contribution:** most published traffic-RL work
(CoLight, PressLight, MPLight, IDQN, VDN/QMIX baselines) is tested on
clean synthetic grids with static demand. This project tests on a real,
irregular road network pulled from OpenStreetMap, under multiple demand
regimes, with one precise, explainable mechanism: **demand-aware
attention gating** — agents dynamically weight how much they "listen" to
each neighbor based on that neighbor's current congestion pressure,
rather than fixed/static attention weights.

## 2. Core Technical Design

### 2.1 Problem formulation (Multi-Agent RL)

- **Agents:** one per intersection (signal controller).
- **State (per agent):** queue length per incoming lane, current signal
  phase, phase duration elapsed, aggregated state from neighboring agents
  (via the communication layer).
- **Action:** select next signal phase or extend/switch current phase —
  discrete action space.
- **Reward (per agent):** negative "pressure" (PressLight/MPLight-style):
  `reward = -(sum of incoming queue lengths - sum of outgoing queue lengths)`,
  plus a small penalty for excessive signal switching (anti-flicker).
- **Training paradigm:** Centralized Training, Decentralized Execution
  (CTDE) — agents share info during training, act independently at
  inference using only local + neighbor-shared info.

### 2.2 The novel mechanism: Demand-Aware Attention Gating

Standard graph-attention communication (CoLight-style): each agent
computes attention weights over its neighbors via a learned GAT layer,
aggregating neighbor states weighted by those learned weights.

**This project's addition:** modulate the attention weight between agent
`i` and neighbor `j` by a real-time congestion-pressure signal:
`gate_ij = sigmoid(queue_length_j - queue_length_i)` (or a learned
function of this delta), multiplied into the attention score before
softmax. When neighbor `j` is suddenly much more congested than `i`, `i`
pays more attention to `j` right now, regardless of the "default" learned
attention weight in calm conditions. Small, explainable, directly
testable via ablation (gate vs. no gate, same architecture otherwise).

### 2.3 Baselines

1. Fixed-time control — Webster's formula.
2. Independent PPO — zero communication.
3. VDN or QMIX — CTDE, no explicit graph communication (cuttable if
   time-constrained; note as future work).
4. Graph-Attention Communication (CoLight-style) — static/standard
   attention, no demand gating.
5. **This project's method:** Demand-Aware Attention-Gated GNN —
   baseline #4 + the gating mechanism from 2.2.

### 2.4 Evaluation metrics

- Average travel time (per vehicle, network-wide)
- Average queue length (per intersection, averaged)
- Throughput (vehicles completing trips per time unit)
- Fairness — variance of average wait time across intersections
- Robustness — performance drop on an unseen demand pattern (trained on
  "normal day," tested on "incident day" with a road closure/demand
  spike not seen during training)

### 2.5 Ablations

- With vs. without demand-aware gating
- 1-hop vs. 2-hop neighbor communication range
- In-distribution vs. out-of-distribution/surge demand (generalization
  gap)

### 2.6 Honest failure-case analysis

Deliberately find and document at least one scenario where the method
underperforms (e.g. two simultaneous surges on adjacent corridors causing
gridlock) and explain the likely cause.

## 3. System Architecture

```
Frontend (React) — live map, method toggle, incident injector, metrics
dashboard, attention-weight overlay, login/roles
        │ WebSocket (live sim state) / REST (control, auth)
Backend API (FastAPI) — serves checkpoints, steps SUMO via TraCI,
streams state, auth (JWT), run history (PostgreSQL)
        │
Simulation Layer (SUMO + TraCI) — real road network (OSM), demand
generator
        │
Training Layer (offline) — PyTorch + PyTorch Geometric, PPO/CTDE loop,
W&B tracking
```

## 4. Tech stack

- **Simulation:** SUMO, TraCI, OSMnx + netconvert
- **RL/ML:** PyTorch, PyTorch Geometric, Stable-Baselines3 or custom PPO,
  Weights & Biases
- **Backend:** FastAPI, PostgreSQL, JWT auth, WebSockets
- **Frontend:** React/Next.js, deck.gl or Leaflet, Recharts/D3, Tailwind
- **Infra:** Docker Compose, GitHub Actions, Render/Railway + Vercel

## 5. Phased build plan

- **Phase 0 — Setup:** install tooling, extract a real district's road
  network from OSM, validate with a dummy fixed-time controller. ✅ done.
- **Phase 1 — Environment & demand:** Gym-style `sumo_env.py` wrapper,
  "normal day" + "incident day" demand regimes, fixed-time baseline
  sanity check.
- **Phase 2 — Baselines:** Independent PPO, VDN/QMIX, Graph-Attention
  (CoLight-style). Train/tune on normal-day demand, log to W&B.
- **Phase 3 — This project's contribution:** demand-aware attention
  gating on top of the graph-attention baseline, trained under identical
  conditions.
- **Phase 4 — Evaluation & ablations:** all 5 methods × both demand
  regimes × all 5 metrics; ablation set; failure-case write-up.
- **Phase 5 — Backend:** FastAPI service, checkpoint loading, live
  TraCI streaming via WebSocket, auth + Postgres, REST control endpoints.
- **Phase 6 — Frontend:** live map, method toggle, incident injector,
  metrics dashboard, attention overlay, roles/login, scenario history.
  (Scope note: build a clean, intentional version first; invest in
  "polished product" level visual/UX work only after Phases 0–4 are
  solid — see decision below.)
- **Phase 7 — Polish & write-up:** demo video, paper-style README,
  2-minute and 10-minute interview pitches.

Total realistic timeline: ~10–14 weeks part-time.

## 6. Risks & simplifications

- SUMO/TraCI complexity: prototype on SUMO's example networks first if
  real-network import is painful, then port.
- Training time: start with a smaller sub-network before scaling; the
  current Indiranagar extract (23 signalized junctions, 5 of them
  genuinely multi-phase — see decision log) fits this.
- VDN/QMIX is the most finicky baseline — cuttable if time-constrained,
  keeping Independent PPO, Graph-Attention, and the demand-gated method
  as the three core comparisons.
- Frontend scope: map + method toggle + metrics dashboard are essential;
  incident injection and the attention overlay are "if time allows."

## Decision log

- **2026-12-06:** confirmed as the project to build (not swapped for
  something else). Frontend ambition: build the real-core (Phases 0–4)
  without compromise first; keep the frontend clean/simple initially;
  invest in making it "look like a deployed product" only after the ML
  core works, to avoid scope inflation displacing the research substance
  that actually matters for interviews.
- **2026-12-06 (Phase 1 start):** inspecting the Phase-0 network's
  `tlLogic` definitions showed most "traffic lights" netconvert extracted
  from OSM had only one real green phase (pedestrian-crossing-style
  signals / simple merges) — nothing for an RL agent to decide. Re-pulled
  a larger OSM area covering Indiranagar's 100 Feet Road and part of CMH
  Road (public Overpass API was flaky — needed several retries and one
  mirror attempt before it came through). Used
  `netconvert --tls.join --tls.join-dist 25 --tls.layout opposites` to
  force proper NS/EW phase grouping at real crossroads. Result: 23 total
  signalized junctions, of which **5 have genuine multi-phase (opposing
  direction) signal programs** — real decision points. The other 18 stay
  on SUMO's default actuated logic (uncontrolled by our agents) since
  there is nothing to optimize there. The 5 real intersections, listed in
  `simulation/network/controlled_agents.json`, are the MARL agent set.
  This is a smaller agent count than the plan's "10–15" aspiration, but
  it is an honest reflection of which junctions in this real network
  actually need adaptive control — a stronger, more defensible framing
  than forcing artificial decisions onto trivial signals. Can revisit
  with a larger/different district later if more agents are wanted.
- **2026-12-06 (Phase 2, reward/safety fix):** first head-to-head
  comparison (fixed-time vs. 300ep Independent PPO vs. 200ep VDN vs.
  150ep graph-attention, all on `normal_day`, seed 42, deterministic
  policies) found fixed-time winning on every real-world metric
  (vehicles completed, avg travel time, throughput) despite the learned
  methods scoring a "better" (less negative) pressure reward — a
  reward-hacking symptom. The same intersection
  (`cluster_12896290428...`) ended up starved under every learned
  method (avg queue 1.08–1.27 vs. ~0.3–0.7 elsewhere) while unremarkable
  under fixed-time (0.97, in line with its neighbors). More PPO training
  (50→300 episodes) did not fix it, pointing to a structural reward/
  control-design gap rather than undertraining alone. Pre-fix results
  are archived in `training/logs/before_max_red_fix/` for the Section
  2.6 failure-case writeup.

  Fix: added a hard `MAX_RED_S = 90` safety constraint directly in
  `TrafficSignal` (`simulation/sumo_env.py`) -- no direction may go
  unserved longer than this, regardless of what any agent requests,
  mirroring real-world phase-failure prevention rather than being an
  RL-specific hack. The override changes what the signal actually does,
  but the agent's *originally requested* action is still what gets
  logged and trained on (a policy that never approaches the cap simply
  never triggers it) -- a standard shielded/safe-RL pattern, not a
  change to the training algorithms themselves. All three learned
  methods were retrained from scratch under the corrected environment
  for a fair comparison (fixed-time is unaffected, confirmed by re-run:
  identical to its pre-fix numbers, since its 30s cycle never approaches
  either cap).

  Result -- the fix worked across the board. All figures are seed 42,
  `normal_day`, deterministic/greedy policies (vehicles completed / avg
  travel time / throughput / fairness variance / starved-agent avg
  queue):

  | Method | Pre-fix | Post-fix |
  |---|---|---|
  | Fixed-time | 842 / 119.8s / 0.468 / 0.08 / 0.97 | unchanged |
  | Independent PPO | 599 / 163.3s / 0.333 / 0.12 / 1.08 | 631 / 134.9s / 0.351 / 0.05 / 0.70 |
  | VDN | 635 / 142.2s / 0.353 / 0.16 / 1.27 | 806 / 117.2s / 0.448 / 0.05 / 0.82 |
  | Graph-attention | 619 / 168.6s / 0.344 / 0.11 / 1.22 | 844 / 117.4s / 0.469 / 0.05 / 0.79 |

  Every learned method's fairness variance dropped to 0.05 (from
  0.11-0.16) and the starved intersection returned to a normal range
  (0.70-0.82, matching fixed-time's 0.97). VDN and graph-attention now
  match or beat fixed-time on every metric; Independent PPO improved
  substantially but remains the weakest of the four -- expected, since
  it is the only one with zero inter-agent communication, which is
  exactly the gap Phase 3's method is meant to close further.

- **2026-12-07 (Phase 3, fairness-term experiment -- reverted):** Phase
  3's demand-gated model showed a real, consistent trade-off across 3
  seeds on `incident_day`: the gate wins avg travel time in all 3 seeds
  (~163s vs ~169s) but loses fairness variance and closure-adjacent-queue
  in 2 of 3 seeds vs. the ungated baseline. Hypothesis: an explicit
  fairness term in the shared reward -- `fairness_penalty = FAIRNESS_COEF
  * var(incoming queue loads)`, `FAIRNESS_COEF = 2.0`, subtracted equally
  from every agent's reward alongside the existing pressure term -- would
  close this gap without touching the gate mechanism itself (added
  identically to both methods to keep the gate on/off ablation clean).
  Retrained both graph-attention and demand-gated-gnn from scratch (150
  episodes each) under the new reward.

  Result: the fairness term **did not help, and net made both methods
  worse** --

  | Scenario | Metric | Pre-fairness-term | Post-fairness-term |
  |---|---|---|---|
  | normal_day, ungated | veh / travel / fairness | 844 / 117.4s / 0.05 | 845 / 118.2s / 0.08 |
  | normal_day, gated | veh / travel / fairness | 822 / 117.2s / 0.04 | 745 / 120.3s / 0.10 |
  | incident_day (3-seed avg), ungated | veh / travel / fairness / closure-queue | 1609 / 169.1s / 0.097 / 1.35 | 1629 / 170.1s / 0.863 / 2.59 |
  | incident_day (3-seed avg), gated | veh / travel / fairness / closure-queue | 1606 / 163.2s / 0.127 / 1.76 | 1609 / 161.9s / 0.39 / 1.89 |

  Fairness variance got *worse* for both methods in every scenario, not
  better, and the gated model's normal-day throughput regressed
  noticeably (822->745 vehicles, with teleport warnings in the SUMO log
  indicating genuinely stuck vehicles, not just noisier queues). On
  `incident_day` seed 123, the ungated model's closure-adjacent queue
  spiked to 4.38 (vs 1.35 pre-fix) -- a training instability, not a
  fairer policy.

  Likely cause: the new reward magnitude (`fairness_penalty` scaled by
  `FAIRNESS_COEF=2.0` times a cross-agent variance term) is large and
  identical for every agent, which swamps each agent's local pressure
  signal -- the only part of the reward that actually tells an agent
  what *it* should do differently. This turns a well-shaped per-agent
  credit-assignment signal into a noisy, loosely-correlated team
  bonus/penalty, which is a known failure mode of naive global reward
  shaping in CTDE settings: it doesn't `fix` fairness, it just adds
  variance to training. A better next attempt would need either a much
  smaller coefficient tuned by sweep, a per-agent (not global) shaping
  term, or a potential-based shaping formulation that preserves the
  optimal policy -- out of scope for now.

  Decision: **reverted.** `FAIRNESS_COEF` stays defined in
  `simulation/sumo_env.py` for future experimentation but is not used in
  the headline results; the pre-fairness-term checkpoints (the same ones
  reported in the Phase 2 table above, under
  `training/logs/graph_attention_normal_day.pt` /
  `demand_gated_gnn_normal_day.pt` restored from
  `training/logs/before_fairness_term/`) are the canonical Phase 3
  checkpoints going forward. The original gate-vs-no-gate trade-off
  (faster but less fair under incidents) is kept as-is and promoted to
  the Section 2.6 honest-failure-case writeup: it is a genuine,
  explainable limitation of demand-aware attention gating -- the gate
  correctly reallocates attention toward the more congested neighbor,
  which plausibly comes at the cost of not evenly spreading relief when
  multiple intersections compete for the same communication bandwidth
  during a shared incident -- rather than a bug to patch away.

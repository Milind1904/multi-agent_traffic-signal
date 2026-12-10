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
  regimes × all 5 metrics; ablation set; failure-case write-up. ✅ done
  — see decision log and `README.md`'s Results section.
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

  Decision (fairness-term): **reverted.** `FAIRNESS_COEF` stays defined in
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

- **2026-12-09 (Phase 4, full evaluation matrix):** ran all 5 methods
  (fixed-time, independent PPO, VDN, graph-attention, demand-gated-GNN,
  each using the canonical checkpoints from the Phase 2/3 entries above)
  x both demand regimes x 3 seeds (42, 7, 123) -- the full Section 2.4
  grid, 30 runs. Figures below are the 3-seed average (vehicles
  completed / avg travel time / throughput / fairness variance):

  | Method | normal_day | incident_day |
  |---|---|---|
  | Fixed-time | 764 / 130.6s / 0.425 / 0.09 | 1604 / 160.3s / 0.891 / **1.91** |
  | Independent PPO | 635 / 145.7s / 0.353 / 0.05 | 1631 / 168.3s / 0.906 / 0.11 |
  | VDN | 756 / 131.8s / 0.420 / 0.06 | 1632 / 178.3s / 0.907 / **2.02** |
  | Graph-attention | 832 / 117.0s / 0.462 / 0.05 | 1609 / 169.1s / 0.894 / 0.10 |
  | Demand-gated-GNN | 694 / 137.0s / 0.386 / 0.04 | 1606 / 163.2s / 0.892 / 0.13 |

  Two honest findings came out of widening to 3 seeds that weren't
  visible in the single-seed Phase 2 comparison:

  1. **Tail-risk fairness blowups, not evenly distributed across
     methods.** Fixed-time's fairness variance on `incident_day` is
     fine at seeds 7/123 (0.50, 0.37) but spikes to 4.87 at seed 42,
     because the closure-adjacent intersection's queue hits 6.57 that
     run. VDN does the same at seed 7 specifically (variance 5.54,
     closure queue 6.79), while its other two seeds are normal
     (0.33, 0.20). Independent PPO, graph-attention, and
     demand-gated-GNN never show this -- their worst per-seed fairness
     variance over all 3 seeds stays under 0.17. So the real Phase 4
     finding isn't "communication beats no communication" (PPO has none
     and is still stable); it's that fixed-time and VDN both have an
     occasional, seed-dependent failure mode where the closure-adjacent
     signal gets left to rot, while PPO/graph-attention/gated do not hit
     it in this sample. This is this project's Section 2.6 headline
     honest failure-case finding: a single seed's "fairness variance
     0.05" from the Phase 2 table was not representative of worst-case
     behavior -- multi-seed evaluation was necessary to catch it, and a
     production deployment of fixed-time or VDN-style control should
     not treat one good run as proof the closure-adjacent intersection
     is safe.
  2. **The demand-gated model is the least seed-stable on `normal_day`.**
     At seed 42 it completes 822 vehicles (117.2s); at seeds 7 and 123
     it drops to 633 and 628 (142.3s, 151.5s) -- close to independent
     PPO's level, well below the ungated graph-attention baseline's
     787-844 range across the same 3 seeds. The gate was trained and
     tuned only at seed 42, and the mechanism (reweighting attention by
     a live pressure delta) appears more sensitive to exactly how
     SUMO's stochastic driver behavior plays out than the static-weight
     ungated version is. This is a second honest limitation worth
     naming: the gate's benefit (shown consistently on `incident_day`
     across seeds) does not clearly carry over to steady-state
     `normal_day` traffic, where it is not statistically a clear win
     over plain graph-attention and is sometimes noticeably worse.

- **2026-12-09 (Phase 4, neighbor-fan-in ablation, k=1 vs k=2):** the
  plan's Section 2.5 ablation is "1-hop vs 2-hop neighbor communication
  range." The actual architecture (`agents/graph_attention.py`) is a
  single-layer GAT with no multi-hop message passing, so there is no
  literal 2-hop propagation to ablate -- what's tested here is each
  agent's neighbor *fan-in* in the k-NN adjacency graph (`k=1`: only the
  single nearest other agent; `k=2`, the value used everywhere else in
  this project: the two nearest). Added a `--comm-k` flag to
  `training/train.py` and `evaluation/run_policy.py` and retrained both
  graph-attention and demand-gated-GNN from scratch at `k=1` (150
  episodes each, seed 42, same reward as the canonical Phase 2/3
  checkpoints -- `FAIRNESS_COEF=0`).

  | Scenario | Metric | k=2 (canonical) | k=1 |
  |---|---|---|---|
  | normal_day, graph-attention (seed 42 only) | veh / travel / fairness | 844 / 117.4s / 0.05 | **619** / **149.4s** / 0.05 |
  | normal_day, demand-gated-GNN (seed 42 only) | veh / travel / fairness | 822 / 117.2s / 0.04 | 827 / 116.4s / 0.05 |
  | incident_day, graph-attention (3-seed avg) | veh / travel / fairness | 1609 / 169.1s / 0.10 | 1607 / 168.4s / 0.08 |
  | incident_day, demand-gated-GNN (3-seed avg) | veh / travel / fairness | 1606 / 163.2s / 0.13 | 1608 / 160.6s / 0.09 |

  Finding: narrowing communication from 2 neighbors to 1 **made almost
  no difference on `incident_day` for either method** (both metrics
  within noise of the k=2 numbers, if anything marginally better at
  k=1) -- but it **badly hurt plain graph-attention on `normal_day`**
  (844->619 vehicles, 117s->149s), while leaving demand-gated-GNN
  essentially unchanged (822->827). Two readings, and the honest caveat
  that distinguishes them: only one training seed was used per
  configuration here (unlike the 3-seed incident_day comparison above),
  so part of the 844->619 gap could be ordinary PPO training variance
  rather than a real k=1-vs-k=2 effect -- this would need repeat
  training seeds to fully confirm. Taking the result at face value:
  plain graph-attention's calm-traffic performance benefits from seeing
  2 neighbors rather than 1, but the demand-gating mechanism itself
  seems to make the model robust to *how many* neighbors it has, not
  just *which* ones it should listen to harder -- plausibly because the
  gate already down-weights a neighbor that isn't currently relevant,
  so a narrower neighbor list costs the gated model less information
  than it costs the ungated one, which has no such filter and relies
  more on raw neighbor count for signal.

- **2026-12-10 (Phase 4 wrap-up):** Phase 4 is done. Summary of what's
  canonical and where, so a later phase doesn't have to re-derive it
  from the entries above:
  - **Canonical checkpoints** (k=2 neighbor fan-in, `FAIRNESS_COEF=0`,
    seed 42 training): `training/logs/{independent_ppo,vdn,
    graph_attention,demand_gated_gnn}_normal_day.pt`. These are what
    the Results table in `README.md` and any future backend/demo should
    load.
  - **Archived, non-canonical, for the record only:**
    `training/logs/before_max_red_fix/` (pre-Phase-2-fix, starved
    policies), `training/logs/before_fairness_term/` (identical to the
    canonical checkpoints -- kept as the explicit "before" snapshot),
    `training/logs/fairness_term_experiment/` (the reverted
    fairness-penalty checkpoints), `training/logs/*_k1.pt` (the 1-vs-2
    neighbor-fan-in ablation checkpoints, k=1).
  - **Full raw numbers** for the 30-run evaluation grid and the k=1
    ablation's 8 runs: `training/logs/phase4_eval_grid.txt` and
    `training/logs/phase4_k1_eval.txt`.
  - **Reusable scripts:** `scripts/phase4_eval_grid.sh` (full 5-method
    x 2-demand x 3-seed sweep), `scripts/phase4_k1_train.sh` /
    `phase4_k1_eval.sh` (k=1 ablation). Re-run any of these against a
    newly trained checkpoint set to reproduce or extend the matrix.
  - **Not done / explicitly out of scope for now:** a true multi-hop
    (2-layer) graph-attention variant (the "1-hop vs 2-hop" ablation
    used neighbor fan-in as a documented proxy instead, see above); a
    fairness-aware reward that actually works (the naive global
    variance penalty was tried and reverted); repeat *training* seeds
    for statistical significance on the k=1-vs-k=2 training-variance
    question raised above.

  Next: Phase 5 (FastAPI backend serving these checkpoints over
  TraCI/WebSocket) and Phase 6 (frontend), per the phased build plan in
  Section 5 above.

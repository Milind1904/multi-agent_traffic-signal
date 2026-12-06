"""Phase 0 sanity check: step the Indiranagar SUMO network with its
default (netconvert-assigned actuated) signal logic and report basic
network-wide metrics, to validate the simulation pipeline before any
RL agents are built.
"""
import argparse
import os
import sys

SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    venv_sumo = os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages", "sumo")
    if os.path.isdir(venv_sumo):
        SUMO_HOME = os.path.abspath(venv_sumo)
        os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))

import traci  # noqa: E402
from traci.constants import LAST_STEP_VEHICLE_HALTING_NUMBER as LAST_STEP_HALTING_NUMBER  # noqa: E402


def run(sumocfg: str, gui: bool = False):
    binary = "sumo-gui" if gui else "sumo"
    sumo_bin = os.path.join(SUMO_HOME, "bin", f"{binary}.exe")
    traci.start([sumo_bin, "-c", sumocfg, "--no-step-log", "true"])

    departed = 0
    arrived = 0
    max_queue_sum = 0
    queue_sum_samples = []

    # Subscribe once; each simulationStep() then returns cached results for
    # all lanes in a single bulk call instead of one round-trip per lane.
    real_lanes = [lane_id for lane_id in traci.lane.getIDList() if not lane_id.startswith(":")]
    for lane_id in real_lanes:
        traci.lane.subscribe(lane_id, [LAST_STEP_HALTING_NUMBER])

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            departed += traci.simulation.getDepartedNumber()
            arrived += traci.simulation.getArrivedNumber()

            results = traci.lane.getAllSubscriptionResults()
            halting = sum(res[LAST_STEP_HALTING_NUMBER] for res in results.values())
            queue_sum_samples.append(halting)
            max_queue_sum = max(max_queue_sum, halting)
    finally:
        traci.close()

    avg_queue = sum(queue_sum_samples) / len(queue_sum_samples) if queue_sum_samples else 0
    print("=== Phase 0 sanity check: dummy/default signal control ===")
    print(f"Vehicles departed: {departed}")
    print(f"Vehicles arrived:  {arrived}")
    print(f"Avg network-wide halting vehicles per step: {avg_queue:.2f}")
    print(f"Max network-wide halting vehicles in a step: {max_queue_sum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", default="simulation/sumocfg/normal_day.sumocfg")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    run(args.sumocfg, args.gui)

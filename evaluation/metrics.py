"""Pretty-printer for TrafficMARLEnv.metrics_summary() (Section 2.4 of
the project plan: travel time, queue length, throughput, fairness).
"""


def print_summary(label: str, summary: dict):
    print(f"=== {label} ===")
    print(f"  Vehicles completed:       {summary['vehicles_completed']}")
    print(f"  Avg travel time (s):      {summary['avg_travel_time_s']:.1f}")
    print(f"  Avg queue length:         {summary['avg_queue_length']:.2f}")
    print(f"  Throughput (veh/s):       {summary['throughput_veh_per_s']:.3f}")
    print(f"  Fairness (queue var.):    {summary['fairness_variance']:.2f}")
    for aid, q in summary["per_agent_avg_queue"].items():
        print(f"    {aid}: avg queue = {q:.2f}")

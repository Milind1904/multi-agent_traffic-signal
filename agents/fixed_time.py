"""Baseline #1: fixed-time signal control. Each agent cycles through its
green phases on a fixed timer, completely ignoring queue state -- the
real-world status quo this project is trying to beat. A simplified
stand-in for Webster's formula (which sets the fixed split from average
demand rather than splitting time evenly); swap in a proper Webster
calculation later if time allows.
"""


class FixedTimeAgents:
    def __init__(self, num_actions: dict, cycle_s: int = 30):
        self.num_actions = num_actions
        self.cycle_s = cycle_s

    def act(self, obs: dict, sim_time: float):
        actions = {}
        for agent_id, n in self.num_actions.items():
            actions[agent_id] = int(sim_time // self.cycle_s) % n
        return actions

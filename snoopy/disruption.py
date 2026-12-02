"""
disruption - spontaneous delays during the run (D74, T1.8 part B). Off unless switched on (config.DISRUPTIONS).

Model: each train gets, with probability `prob`, one delay of `minutes` (uniform range) at a random step of its
journey in the scenario's initial plan. Drawn per scenario seed on a separate random stream, so the scenario
itself is unchanged and every policy meets the same delays.

A delay of d minutes at step t is written into the plan as a hold, so the plan stays exact (plan = run, D21):
  on the grid at t (cell c)     hold on c until the step it would have left c + d
  not departed yet at t         hold before departure until its planned entry + d (a late start)
  already arrived at t          nothing happens (the delay is skipped)
The dispatcher executes the hold like any other hold; conflicts it causes are found and decided afterwards
(snoopy/env.py), with options that would change the past masked (snoopy/timing.py).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from snoopy.adapter import project_schedule

STREAM = 74_074            # second key of the random stream (separate from the scenario generator)


@dataclass(frozen=True)
class Disruption:
    train: int
    step: int              # the delay starts after this step has been executed
    minutes: int


def draw(timetable, scenario_seed: int, cfg: Dict) -> List[Disruption]:
    """Delays for one scenario, sorted by step (then train). cfg: prob, minutes=(lo, hi)."""
    rng = np.random.default_rng([int(scenario_seed), STREAM])
    lo, hi = cfg["minutes"]
    out = []
    for tid in sorted(timetable.schedules):
        hit, u_step, u_min = rng.random(), rng.random(), rng.integers(lo, hi + 1)    # same draws for every train
        if hit >= cfg["prob"]:
            continue
        positions, _ = project_schedule(timetable.schedules[tid])
        if not positions:
            continue
        steps = sorted(positions)
        out.append(Disruption(tid, int(steps[min(int(u_step * len(steps)), len(steps) - 1)]), int(u_min)))
    return sorted(out, key=lambda d: (d.step, d.train))


def apply(timetable, d: Disruption) -> Optional[str]:
    """Write the delay into the plan. Returns "running", "before_departure" or None (train already arrived)."""
    s = timetable.get_schedule(d.train)
    positions, arrival = project_schedule(s)
    if not positions or arrival is None:
        return None
    first = min(positions)
    if d.step < first:                                   # not on the grid yet: late start
        s.add_hold(None, first + d.minutes)
        kind = "before_departure"
    elif d.step in positions:
        cell = positions[d.step]
        leave = next((t for t in range(d.step + 1, arrival) if positions.get(t) != cell), arrival)
        s.add_hold(cell, leave + d.minutes)
        kind = "running"
    else:                                                # arrived before the delay
        return None
    _, new_arrival = project_schedule(s)
    if new_arrival is not None:
        s.planned_arrival = new_arrival
    s.disruption_minutes = getattr(s, "disruption_minutes", 0) + d.minutes
    return kind

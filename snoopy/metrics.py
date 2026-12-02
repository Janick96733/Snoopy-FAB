"""
metrics - the goal metric vector [delay, pax_delay, late_trains] (D37) and the
reported-only metrics (D38), for a planned timetable (projection) or a
Flatland run (actual arrivals).

1 step = 1 minute (D34), so pax_delay is in passenger-minutes:
    delay       = sum over trains of max(0, arrival - official arrival)
    pax_delay   = sum of passengers x delay
                  + sum over missed connections of transfer passengers x frequency
    late_trains = number of trains with delay > PUNCTUALITY_THRESHOLD

A train without an arrival (no route in the plan, not arrived in the run)
counts with MISSING_DELAY.
"""

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

from snoopy.adapter import project_schedule

# ---------------- toggles ----------------
PUNCTUALITY_THRESHOLD = 3     # steps (= minutes); late = delay > threshold
MISSING_DELAY = 200           # delay counted for a train that never arrives
# -----------------------------------------

METRIC_NAMES = ("delay", "pax_delay", "late_trains")


@dataclass
class EpisodeMetrics:
    delay: float
    pax_delay: float
    late_trains: int
    # reported, not optimized (D38)
    missed_connections: int
    max_delay: float
    reroutes: int
    holds: int

    def vector(self) -> Tuple[float, float, float]:
        return (self.delay, self.pax_delay, float(self.late_trains))

    def as_dict(self) -> dict:
        return asdict(self)


def metrics_from_arrivals(timetable, train_infos: Dict, arrivals: Dict[int, Optional[int]]) -> EpisodeMetrics:
    delay_sum = pax = 0.0
    late = missed = 0
    max_delay = 0.0
    for tid, sched in timetable.schedules.items():
        info = train_infos.get(tid)
        arr = arrivals.get(tid)
        d = MISSING_DELAY if arr is None else max(0, arr - sched.original_planned_arrival)
        delay_sum += d
        max_delay = max(max_delay, d)
        late += int(d > PUNCTUALITY_THRESHOLD)
        if info is not None:
            pax += info.passenger_count * d
            if info.misses_connection(arr):
                missed += 1
                pax += info.transfer_passengers * info.connection_frequency
    reroutes = sum(1 for s in timetable.schedules.values() if s.was_rerouted)
    holds = sum(len(s.get_holds()) for s in timetable.schedules.values())
    return EpisodeMetrics(delay_sum, pax, late, missed, max_delay, reroutes, holds)


def plan_metrics(timetable, train_infos: Dict) -> EpisodeMetrics:
    """Metrics of the planned timetable (projection, before execution)."""
    arrivals = {tid: project_schedule(s)[1] for tid, s in timetable.schedules.items()}
    return metrics_from_arrivals(timetable, train_infos, arrivals)


def run_metrics(timetable, train_infos: Dict) -> EpisodeMetrics:
    """Metrics of a Flatland run (uses schedule.actual_arrival)."""
    arrivals = {tid: s.actual_arrival for tid, s in timetable.schedules.items()}
    return metrics_from_arrivals(timetable, train_infos, arrivals)


def delta(before: EpisodeMetrics, after: EpisodeMetrics) -> Tuple[float, float, float]:
    """Per-decision change of the goal metrics (after - before)."""
    return tuple(a - b for a, b in zip(after.vector(), before.vector()))


def reward(delta_m, goal_w, scales) -> float:
    """r = -sum_k w_k * delta_k / s_k (master, Reward). Sums over an episode to
    -w . (final plan metrics - initial plan metrics) / s."""
    return -float(sum(w * d / s for w, d, s in zip(goal_w, delta_m, scales)))

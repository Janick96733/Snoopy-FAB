"""
obs_builder - conflict + timetable -> DecisionContext (named facts) -> observation vector.

Only facts known before the decision (D3): nothing about the options' outcomes.
The rules (4b) read the DecisionContext; Snoopy reads the vector built from it.

Minimal input (D40, D52), 29 values:
  per train A and B (9 each):
    delay, passengers, transfer passengers, connection slack, connection frequency,
    remaining route, buffer to other trains, followers, already held/rerouted
  conflict (5): time, at junction, congestion, open conflict pairs, decision index
  geometry one-hot (3): following (same direction through the conflict cell),
    opposing (head-on directions), crossing (everything else, e.g. merging or at a target)
  goal weights w (3)  - always the last 3 values
Full input (input ablation in 4c), 43 values: minimal + per train type one-hot (4) and
priority (1), time of day one-hot (3), freight share (1).
Style input (RQ2 Study 2, D69), 57 values: minimal + train type one-hot of A and B (8) + local facts of
the 4 options for the held train (valid, immediate extra delay, misses connection: 12) + style theta (8),
built by build_obs() (needs the option table and theta; snoopy/style.py).
The KPI goal weights w are always at GOAL_SLICE (values 26-28) in every variant.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from snoopy import config as C
from snoopy.adapter import project_timetable

# ---------------- toggles ----------------
FOLLOWER_CELLS = 10        # look-ahead cells after the conflict cell for "followers"
FOLLOWER_WINDOW = 10       # steps
CONGESTION_RADIUS = 3      # cells (Manhattan) around the conflict cell
CONGESTION_WINDOW = 10     # steps (±)
BUFFER_CAP = 20            # steps
# -----------------------------------------

TYPES = ("passenger_express", "passenger_local", "freight", "maintenance")
TIMES_OF_DAY = ("night", "offpeak", "peak")
GEOMETRIES = ("following", "opposing", "crossing")
N_TRAIN_FEATURES = 9
N_MINIMAL = 2 * N_TRAIN_FEATURES + 5 + len(GEOMETRIES) + 3
OBS_SIZE = {"minimal": N_MINIMAL, "full": N_MINIMAL + 2 * 5 + 3 + 1, "style": N_MINIMAL + 2 * 4 + 12 + 8}
GOAL_SLICE = slice(N_MINIMAL - 3, N_MINIMAL)      # KPI goal weights w in every variant


@dataclass
class TrainFacts:
    train_id: int
    train_type: str             # cue only (D32), not in the minimal input
    passengers: int
    transfer_passengers: int    # 0 = no connection
    connection_slack: int       # transfer window end - projected arrival (steps), 0 if no connection
    connection_frequency: int   # minutes, 0 if no connection
    delay: int                  # projected delay vs official timetable
    remaining_route: int        # cells from the conflict cell to the target
    buffer: int                 # smallest time gap to another train on its remaining route (capped)
    followers: int              # trains using its next cells shortly after it
    held_or_rerouted: bool
    priority: float             # default solver only, not in the minimal input


@dataclass
class DecisionContext:
    train_a: TrainFacts
    train_b: TrainFacts
    conflict_time: int
    conflict_kind: str
    at_junction: bool
    congestion: int
    open_conflicts: int
    decision_idx: int
    time_of_day: Optional[str]
    freight_share: float
    geometry: str = "crossing"          # following | opposing | crossing (D52)
    goal_w: np.ndarray = field(default_factory=lambda: np.zeros(3))


def conflict_geometry(route_a, route_b, cell) -> str:
    """following: both trains leave the conflict cell towards the same next cell;
    opposing: one train's next cell is the other's previous cell; crossing: everything else."""
    ra, rb, cell = [tuple(c) for c in route_a], [tuple(c) for c in route_b], tuple(cell)

    def nxt(r):
        return r[r.index(cell) + 1] if cell in r and r.index(cell) + 1 < len(r) else None

    def prv(r):
        return r[r.index(cell) - 1] if cell in r and r.index(cell) > 0 else None
    na, nb, pa, pb = nxt(ra), nxt(rb), prv(ra), prv(rb)
    if na is not None and na == nb:
        return "following"
    if (na is not None and na == pb) or (nb is not None and nb == pa):
        return "opposing"
    return "crossing"


def _first_step_at(positions: Dict[int, tuple], cell) -> Optional[int]:
    steps = [t for t, c in positions.items() if tuple(c) == tuple(cell)]
    return min(steps) if steps else None


def _train_facts(tid, other, conflict, tt, infos, priorities, pos, arr, cell_times) -> TrainFacts:
    s, info = tt.schedules[tid], infos.get(tid)
    p = pos.get(tid, {})
    arrival = arr.get(tid)
    delay = max(0, (arrival if arrival is not None else s.original_planned_arrival) - s.original_planned_arrival)
    route = [tuple(c) for c in s.route]
    k = route.index(tuple(conflict.cell)) if tuple(conflict.cell) in route else 0
    remaining = route[k:]
    t_conf = _first_step_at(p, conflict.cell) or conflict.timestep
    # buffer: smallest |t - t_other| on the remaining route, other trains except the counterpart
    buffer = BUFFER_CAP
    for t, c in p.items():
        if t < t_conf:
            continue
        for t2, o in cell_times.get(tuple(c), ()):
            if o not in (tid, other):
                buffer = min(buffer, abs(t - t2))
    # followers: other trains that use its next cells within FOLLOWER_WINDOW after it
    nxt = remaining[1:1 + FOLLOWER_CELLS]
    my_t = {tuple(c): t for t, c in p.items()}
    followers = set()
    for c in nxt:
        if c not in my_t:
            continue
        for t2, o in cell_times.get(c, ()):
            if o not in (tid, other) and 0 <= t2 - my_t[c] <= FOLLOWER_WINDOW:
                followers.add(o)
    has_conn = info is not None and info.has_connection
    return TrainFacts(
        train_id=tid,
        train_type=info.train_type.value if info else "passenger_local",
        passengers=info.passenger_count if info else 0,
        transfer_passengers=info.transfer_passengers if has_conn else 0,
        connection_slack=(info.transfer_window_end - (arrival if arrival is not None else s.planned_arrival))
        if has_conn else 0,
        connection_frequency=info.connection_frequency if has_conn else 0,
        delay=delay,
        remaining_route=len(remaining),
        buffer=buffer,
        followers=len(followers),
        held_or_rerouted=bool(s.get_holds()) or bool(s.was_rerouted),
        priority=float(priorities.get(tid, 0.0)),
    )


def build_context(timetable, infos: Dict, priorities: Dict, conflict, train_a: int, train_b: int,
                  junctions: Sequence, open_conflicts: int, decision_idx: int,
                  time_of_day: Optional[str], goal_w: Sequence[float]) -> DecisionContext:
    pos, arr = project_timetable(timetable)
    cell_times: Dict[tuple, List] = {}
    for t_id, p in pos.items():
        for t, c in p.items():
            cell_times.setdefault(tuple(c), []).append((t, t_id))
    a = _train_facts(train_a, train_b, conflict, timetable, infos, priorities, pos, arr, cell_times)
    b = _train_facts(train_b, train_a, conflict, timetable, infos, priorities, pos, arr, cell_times)
    cr, cc = conflict.cell
    congestion = set()
    for (r, c), entries in cell_times.items():
        if abs(r - cr) + abs(c - cc) <= CONGESTION_RADIUS:
            for t, o in entries:
                if o not in (train_a, train_b) and abs(t - conflict.timestep) <= CONGESTION_WINDOW:
                    congestion.add(o)
    freight = sum(1 for i in infos.values() if i.train_type.value == "freight")
    return DecisionContext(
        train_a=a, train_b=b, conflict_time=int(conflict.timestep), conflict_kind=conflict.kind,
        at_junction=tuple(conflict.cell) in {tuple(j) for j in junctions},
        congestion=len(congestion), open_conflicts=open_conflicts, decision_idx=decision_idx,
        time_of_day=time_of_day, freight_share=freight / max(len(infos), 1),
        geometry=conflict_geometry(timetable.schedules[train_a].route, timetable.schedules[train_b].route,
                                   conflict.cell),
        goal_w=np.asarray(goal_w, dtype=np.float32))


def _clip(x, lo=0.0, hi=1.0):
    return float(min(max(x, lo), hi))


def _train_vec(f: TrainFacts) -> List[float]:
    return [
        _clip(f.delay / 50),
        _clip(f.passengers / 500),
        _clip(f.transfer_passengers / 200),
        _clip(f.connection_slack / 20, -1.0, 1.0),
        _clip(f.connection_frequency / 120),
        _clip(f.remaining_route / 100),
        _clip(f.buffer / BUFFER_CAP),
        _clip(f.followers / 5),
        1.0 if f.held_or_rerouted else 0.0,
    ]


def build_obs(variant: str, ctx: DecisionContext, table=None, theta=None) -> np.ndarray:
    """Observation of any variant for one decision. "style" needs the option table (snoopy.action_mapper)
    and theta (None = no personal style, zeros)."""
    if variant != "style":
        return to_obs(ctx, variant)
    from snoopy import style
    base = to_obs(ctx, "minimal")
    th = np.zeros(style.N_TERMS) if theta is None else theta
    out = np.concatenate([base, np.asarray(style.obs_part(ctx, style.option_facts(ctx, table), th), dtype=np.float32)])
    assert out.shape == (OBS_SIZE["style"],)
    return out.astype(np.float32)


def to_obs(ctx: DecisionContext, variant: str = None) -> np.ndarray:
    variant = variant or C.OBS_VARIANT
    if variant == "style":
        raise ValueError('variant "style" needs the option table and theta: use build_obs()')
    v = _train_vec(ctx.train_a) + _train_vec(ctx.train_b) + [
        _clip(ctx.conflict_time / C.HORIZON),
        1.0 if ctx.at_junction else 0.0,
        _clip(ctx.congestion / 5),
        _clip(ctx.open_conflicts / 10),
        _clip(ctx.decision_idx / C.MAX_DECISIONS),
    ] + [1.0 if ctx.geometry == g else 0.0 for g in GEOMETRIES] + [float(x) for x in ctx.goal_w]
    if variant == "full":
        for f in (ctx.train_a, ctx.train_b):
            v += [1.0 if f.train_type == t else 0.0 for t in TYPES] + [_clip(f.priority / 10)]
        v += [1.0 if ctx.time_of_day == t else 0.0 for t in TIMES_OF_DAY] + [_clip(ctx.freight_share)]
    out = np.asarray(v, dtype=np.float32)
    assert out.shape == (OBS_SIZE[variant],)
    return out

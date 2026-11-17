"""
projection - single source of truth for where a train will be and when (D21).

Mirrors how TimetableDispatcher + Flatland 4.2.6 actually move trains
(measured, see tests/test_core.py::test_projection_matches_flatland_free_run):

  * A train with planned_departure d appears on route[0] at step d + 1.
  * A pre-departure hold (cell None, until u) delays that to max(d + 1, u).
  * It advances one cell per step (speed 1.0).
  * A hold at cell c until u: the train stays on c and moves on at step u
    (next cell at max(t_arrive_c + 1, u)).
  * It is removed from the grid when it reaches route[-1]; the target cell
    is never occupied. Arrival step = the step it would enter route[-1].
  * The dispatcher only moves a train into a cell that is free BEFORE the
    step. So a cell entered at step t must not have been occupied by another
    train at step t - 1 (headway). This also covers head-on swaps.
  * Arriving counts as ENTERING the target cell at the arrival step (Flatland
    lets only one train enter a cell per step, and blocks entry into a cell
    that is occupied), but the target is not occupied afterwards.

Conflict types reported by find_conflicts():
  'same_cell'  two trains on the same cell at the same step
  'head_on'    two trains swap cells between t-1 and t
  'headway'    a train enters a cell another train occupied at t-1
"""

from typing import Dict, List, Optional, Tuple

Cell = Tuple[int, int]


def project_schedule(schedule, current_step: int = 0, agent=None) -> Tuple[Dict[int, Cell], Optional[int]]:
    """
    Project one train.

    Args:
        schedule:     TrainSchedule
        current_step: simulation step "now" (0 when planning)
        agent:        optional Flatland agent; if it is on the grid, projection
                      starts at its current position at current_step; if it is
                      DONE, the result is empty.

    Returns:
        (positions, arrival_step) with positions = {step: cell}.
        arrival_step is None if the train has no usable route.
    """
    route = [tuple(c) for c in (schedule.route or [])]
    if len(route) < 2:
        return {}, None

    holds = schedule.get_holds()
    pre_until = max([u for c, u in holds if c is None], default=None)
    mid_holds: Dict[Cell, int] = {}
    for c, u in holds:
        if c is not None:
            mid_holds[tuple(c)] = max(u, mid_holds.get(tuple(c), u))

    speed = getattr(schedule, "speed", 1.0) or 1.0
    steps_per_cell = int(round(1.0 / speed)) if speed < 1.0 else 1

    start_idx = 0
    if agent is not None:
        state_name = agent.state.name if hasattr(agent.state, "name") else str(agent.state)
        if "DONE" in state_name:
            return {}, None
        if agent.position is not None:
            pos = tuple(agent.position)
            if pos not in route:
                return {}, None
            start_idx = route.index(pos)
            t = current_step
        else:
            t = max(schedule.planned_departure + 1, current_step + 1)
            if pre_until is not None:
                t = max(t, pre_until)
    else:
        t = schedule.planned_departure + 1
        if pre_until is not None:
            t = max(t, pre_until)

    positions: Dict[int, Cell] = {}
    for idx in range(start_idx, len(route) - 1):
        cell = route[idx]
        leave = t + steps_per_cell
        if cell in mid_holds:
            leave = max(leave, mid_holds[cell])
        for step in range(t, leave):
            positions[step] = cell
        t = leave
    arrival = t  # step at which the train would enter route[-1] -> removed
    return positions, arrival


def arrival_entries(timetable, arrivals: Dict[int, Optional[int]]) -> Dict[int, Tuple[Cell, int]]:
    """{train: (target cell, arrival step)} for find_conflicts()."""
    out = {}
    for tid, arr in arrivals.items():
        sched = timetable.get_schedule(tid)
        if arr is not None and sched is not None and sched.route:
            out[tid] = (tuple(sched.route[-1]), arr)
    return out


def project_timetable(timetable, env=None, current_step: int = 0,
                      train_ids=None) -> Tuple[Dict[int, Dict[int, Cell]], Dict[int, Optional[int]]]:
    """Project all (or the given) trains. Returns (positions_by_train, arrival_by_train)."""
    ids = train_ids if train_ids is not None else list(timetable.schedules.keys())
    positions, arrivals = {}, {}
    for tid in ids:
        sched = timetable.get_schedule(tid)
        if sched is None:
            continue
        agent = env.agents[tid] if env is not None else None
        positions[tid], arrivals[tid] = project_schedule(sched, current_step, agent)
    return positions, arrivals


def find_conflicts(positions: Dict[int, Dict[int, Cell]],
                   only_pairs=None,
                   entries: Optional[Dict[int, Tuple[Cell, int]]] = None) -> List[Tuple[int, int, Cell, int, str]]:
    """
    All conflicts between projected trains, sorted by time (earliest first, K15).

    entries: optional {train: (target cell, arrival step)} - arrival moves into
    the target cell (see module docstring). Use arrival_entries().

    Returns list of (train_a, train_b, cell, step, type) with train_a < train_b.
    `cell` is the cell entered by the later train (headway) or the shared cell.
    """
    # occupancy[step][cell] = train
    occupancy: Dict[int, Dict[Cell, List[int]]] = {}
    for tid, pos in positions.items():
        for t, c in pos.items():
            occupancy.setdefault(t, {}).setdefault(c, []).append(tid)

    found = {}

    def add(a, b, cell, t, kind):
        if a == b:
            return
        if only_pairs is not None and (min(a, b), max(a, b)) not in only_pairs:
            return
        key = (min(a, b), max(a, b), t, kind)
        if key not in found:
            found[key] = (min(a, b), max(a, b), cell, t, kind)

    for t in sorted(occupancy):
        cells_now = occupancy[t]
        for cell, trains in cells_now.items():
            if len(trains) > 1:
                for i in range(len(trains)):
                    for j in range(i + 1, len(trains)):
                        add(trains[i], trains[j], cell, t, "same_cell")
        prev = occupancy.get(t - 1, {})
        for cell, trains in cells_now.items():
            for b in trains:
                # b "enters" cell at t if it was not on it at t-1
                if positions[b].get(t - 1) == cell:
                    continue
                for a in prev.get(cell, []):
                    if a == b:
                        continue
                    # swap (head-on) if a is now where b was
                    b_prev = positions[b].get(t - 1)
                    if b_prev is not None and positions[a].get(t) == b_prev:
                        add(a, b, cell, t, "head_on")
                    else:
                        add(a, b, cell, t, "headway")

    if entries:
        arriving: Dict[Tuple[Cell, int], List[int]] = {}
        for b, (cell, t) in entries.items():
            if b not in positions:
                continue
            arriving.setdefault((cell, t), []).append(b)
            for a in occupancy.get(t, {}).get(cell, []):
                add(a, b, cell, t, "same_cell")
            for a in occupancy.get(t - 1, {}).get(cell, []):
                add(a, b, cell, t, "headway")
        for (cell, t), trains in arriving.items():
            for i in range(len(trains)):
                for j in range(i + 1, len(trains)):
                    add(trains[i], trains[j], cell, t, "same_cell")
    return sorted(found.values(), key=lambda x: (x[3], x[0], x[1]))


def conflict_pairs(conflicts) -> set:
    return {(a, b) for a, b, _, _, _ in conflicts}

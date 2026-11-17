"""
conflict - conflict detection and resolution options.

Components:
- ConflictDetector: projects train positions (core.projection) and finds conflicts
- ResolutionGenerator: computes WAIT and REROUTE options for a conflict
- apply_resolution(): the ONE function that applies an option to a timetable (D24)
The automatic resolution loop is core.resolver.resolve_all_conflicts_safe.

Fixed in this version:
  K2/K26  delay_added = honest projected arrival delay; ranking penalty is separate
  K5/K18  holds are modelled exactly as the dispatcher executes them (Projection)
  K7      reroutes are checked against the priority train with holds and spawn offset
  K15     conflicts are returned earliest first
  K19     WAIT holds before the shared section; minimal conflict-free hold end
  K20/K21 several holds per train; reroutes drop holds that are not on the new route
  K27     hold-cell penalty only counts trains during the actual hold window
  K34     routes honour the start direction
  K43     route cache keyed by map content, not object id
  K42     REROUTE considers every route up to shortest + ROUTE_SLACK cells
          (was: the 5 shortest found by a pruned BFS)
"""

import copy
import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Tuple, Optional, Set
from flatland.envs.rail_generators import RailEnvTransitions

from core.projection import project_schedule, find_conflicts, arrival_entries
from core.map_loader import grid_key

# WAIT search: how far past the "section cleared" estimate we keep looking
WAIT_SEARCH_EXTRA = 60
# REROUTE search (K42): all routes up to shortest + ROUTE_SLACK cells,
# bounded by ROUTE_CAP routes and ROUTE_NODE_BUDGET search steps per search
ROUTE_SLACK = 15
ROUTE_CAP = 500
ROUTE_NODE_BUDGET = 300_000
_ROUTE_CACHE: Dict = {}
HOLD_PENALTY_PER_TRAIN = 20


class ResolutionType(Enum):
    """Type of resolution for a conflict."""
    REROUTE = "reroute"  # Send train via alternative route
    WAIT = "wait"        # Hold train until path is clear


@dataclass
class Conflict:
    """Represents a detected conflict between two trains."""
    train_a: int
    train_b: int
    cell: Tuple[int, int]
    timestep: int
    kind: str = "same_cell"   # 'same_cell' | 'head_on' | 'headway'


@dataclass
class Resolution:
    """Represents a resolution for a conflict."""
    resolution_type: ResolutionType
    train_to_delay: int  # Train that gets delayed (rerouted or waits)
    delay_added: int     # Projected arrival delay vs. before this resolution (honest, K2)

    # For REROUTE resolutions
    original_route: Optional[List[Tuple[int, int]]] = None
    new_route: Optional[List[Tuple[int, int]]] = None

    # For WAIT resolutions
    wait_until: Optional[int] = None  # Timestep when train can proceed
    wait_at_cell: Optional[Tuple[int, int]] = None  # Cell where train waits (None = before departure)

    # Ranking only, never counted as delay (K2, D24)
    rank_penalty: float = 0.0
    train_with_priority: Optional[int] = None


# ============== APPLY (single entry point, D24) ==============

def apply_resolution(timetable, option: Resolution, env=None, current_step: int = 0) -> int:
    """
    Apply a resolution option to the timetable. Used by every path
    (core.resolver, scenarios.manager manual hook, Snoopy).

    Bookkeeping:
      REROUTE -> route replaced, holds not on the new route dropped, reroute_delay_added
      WAIT    -> hold added (several holds allowed), wait_delay_added
      planned_arrival is recomputed from the projection (never accumulated).
      original_planned_arrival is never touched.

    Returns the delay added.
    """
    schedule = timetable.get_schedule(option.train_to_delay)
    if schedule is None:
        return 0
    if option.resolution_type == ResolutionType.REROUTE:
        schedule.route = [tuple(c) for c in option.new_route]
        schedule.drop_holds_not_on_route()
        schedule.was_rerouted = True
        schedule.reroute_delay_added = (schedule.reroute_delay_added or 0) + option.delay_added
    elif option.resolution_type == ResolutionType.WAIT:
        schedule.add_hold(option.wait_at_cell, option.wait_until)
        schedule.wait_delay_added = (getattr(schedule, "wait_delay_added", 0) or 0) + option.delay_added
    agent = env.agents[option.train_to_delay] if env is not None else None
    _, arrival = project_schedule(schedule, current_step, agent)
    if arrival is not None:
        schedule.planned_arrival = arrival
    return option.delay_added


# ============== CONFLICT DETECTOR ==============

class ConflictDetector:
    """Detects conflicts by projecting train positions over time (shared Projection)."""

    def __init__(self, env, timetable):
        self.env = env
        self.timetable = timetable

    def project_train_positions(self, train_id, current_step) -> Dict[int, Tuple[int, int]]:
        """Project where a train will be at each future timestep ({} if not in the timetable)."""
        schedule = self.timetable.get_schedule(train_id)
        if schedule is None:
            return {}
        positions, _ = project_schedule(schedule, current_step, self.env.agents[train_id])
        return positions

    def detect_conflicts(self, current_step) -> Tuple[List[Conflict], Dict]:
        """
        Find all conflicts between trains in the timetable, earliest first (K15).

        Detects same cell at same time, head-on swaps and headway violations
        (entering a cell another train occupied one step earlier).

        Returns:
            (conflicts, projections) where projections covers every agent id
            ({} for agents not in the timetable).
        """
        projections, arrivals = {}, {}
        for i in range(self.env.get_num_agents()):
            schedule = self.timetable.get_schedule(i)
            if schedule is None:
                projections[i] = {}
                continue
            projections[i], arrivals[i] = project_schedule(schedule, current_step, self.env.agents[i])
        active = {i: p for i, p in projections.items() if p}
        entries = arrival_entries(self.timetable, {i: arrivals.get(i) for i in active})
        conflicts = [Conflict(train_a=a, train_b=b, cell=cell, timestep=t, kind=kind)
                     for a, b, cell, t, kind in find_conflicts(active, entries=entries)]
        return conflicts, projections


# ============== RESOLUTION GENERATOR ==============

class ResolutionGenerator:
    """Generates resolution options (WAIT / REROUTE) for conflicts."""

    def __init__(self, env, current_step: int = 0):
        self.env = env
        self.current_step = current_step
        self.rail_trans = RailEnvTransitions()
        self.last_route_search_truncated = False
        self._grid_key = grid_key(env.rail.grid)

    # ---------- helpers ----------

    def _project(self, schedule, train_id):
        return project_schedule(schedule, self.current_step, self.env.agents[train_id])

    def _pair_conflicts(self, tid_a, pos_a, tid_b, pos_b, arr_a=None, arr_b=None, sched_a=None, sched_b=None):
        entries = {}
        if arr_a is not None and sched_a is not None:
            entries[tid_a] = (tuple(sched_a.route[-1]), arr_a)
        if arr_b is not None and sched_b is not None:
            entries[tid_b] = (tuple(sched_b.route[-1]), arr_b)
        return find_conflicts({tid_a: pos_a, tid_b: pos_b}, entries=entries)

    def _current_index(self, train_id, route):
        agent = self.env.agents[train_id]
        if agent.position is None:
            return -1
        pos = tuple(agent.position)
        return route.index(pos) if pos in route else len(route)

    def calculate_wait_cost(
        self,
        train_to_wait: int,
        train_with_priority: int,
        conflict: Conflict,
        timetable,
        projections: Dict[int, Dict[int, Tuple[int, int]]]
    ) -> Tuple[float, int, Optional[Tuple[int, int]]]:
        """
        Hold `train_to_wait` just before the section it shares with the priority
        train around the conflict, until the earliest step at which the pair is
        conflict-free.

        Returns (wait_cost, wait_until, wait_at_cell); wait_at_cell None means a
        pre-departure hold. Returns (inf, -1, None) if waiting cannot help.
        """
        INF = (float('inf'), -1, None)
        sw = timetable.get_schedule(train_to_wait)
        sp = timetable.get_schedule(train_with_priority)
        if sw is None or sp is None or not sw.route or not sp.route:
            return INF
        route_w = [tuple(c) for c in sw.route]
        pos_w_old, arr_w_old = self._project(sw, train_to_wait)
        pos_p, arr_p = self._project(sp, train_with_priority)
        if not pos_w_old or not pos_p or arr_w_old is None:
            return INF
        p_cells = set(pos_p.values()) | {tuple(sp.route[-1])}

        # conflict position on the waiting train's route
        if tuple(conflict.cell) in route_w:
            idx = route_w.index(tuple(conflict.cell))
        else:
            idx = next((i for i, c in enumerate(route_w) if c in p_cells), None)
            if idx is None:
                return INF
        start = idx
        while start > 0 and route_w[start - 1] in p_cells:
            start -= 1
        end = idx
        while end + 1 < len(route_w) and route_w[end + 1] in p_cells:
            end += 1
        section = set(route_w[start:end + 1])

        cur_idx = self._current_index(train_to_wait, route_w)
        if start <= 1 and cur_idx < 0:
            hold_cell = None                      # not spawned yet: hold off-grid
            earliest = sw.planned_departure + 1
        else:
            if start - 1 < max(cur_idx, 0):
                return INF                        # already past the hold point
            hold_cell = route_w[start - 1]
            t_at = [t for t, c in pos_w_old.items() if c == hold_cell]
            if not t_at:
                return INF
            earliest = min(t_at) + 1

        clear = max([t for t, c in pos_p.items() if c in section], default=earliest)
        upper = max(clear + 3, earliest) + WAIT_SEARCH_EXTRA
        for until in range(earliest, upper + 1):
            trial = copy.copy(sw)
            trial.holds = list(sw.get_holds())
            trial.add_hold(hold_cell, until)
            pos_w, arr_w = self._project(trial, train_to_wait)
            if not self._pair_conflicts(train_to_wait, pos_w, train_with_priority, pos_p,
                                        arr_w, arr_p, trial, sp):
                return (max(0, arr_w - arr_w_old), until, hold_cell)
        return INF

    # ---------- REROUTE (K7) ----------

    def calculate_reroute_option(
        self,
        train_to_reroute: int,
        train_with_priority: int,
        timetable,
    ) -> Tuple[float, List[Tuple[int, int]], List[Tuple[int, int]]]:
        """
        Cheapest alternative route that is conflict-free with the priority train
        (holds, spawn offset and headway included).

        Returns (reroute_cost, original_route, new_route); (inf, original, []) if none.
        """
        sr = timetable.get_schedule(train_to_reroute)
        sp = timetable.get_schedule(train_with_priority)
        if sr is None or train_to_reroute >= len(self.env.agents):
            return (float('inf'), [], [])
        original_route = [tuple(c) for c in sr.route]
        pos_r_old, arr_old = self._project(sr, train_to_reroute)
        if arr_old is None:
            return (float('inf'), original_route, [])
        pos_p, arr_p = self._project(sp, train_with_priority) if sp is not None else ({}, None)

        agent = self.env.agents[train_to_reroute]
        if agent.position is None:
            start = original_route[0]
            start_direction = int(agent.initial_direction)
        else:
            start = tuple(agent.position)
            start_direction = int(agent.direction)
        target = tuple(agent.target)

        cur = original_route.index(start) if (agent.position is not None and start in original_route) else 0
        earliest_start = sr.planned_departure if agent.position is None else self.current_step

        best_cost, best_route, best_arrival = float('inf'), None, None
        for route in self.enumerate_routes(start, target, start_direction):
            # arrival can never be earlier than start + remaining cells: stop once
            # no remaining (longer) route can beat the best one
            if best_arrival is not None and earliest_start + len(route) >= best_arrival:
                break
            if agent.position is not None:
                route = original_route[:cur] + route      # keep the part already driven
            if route == original_route:
                continue
            trial = copy.copy(sr)
            trial.route = route
            trial.holds = list(sr.get_holds())
            trial.drop_holds_not_on_route()
            pos_r, arr_r = self._project(trial, train_to_reroute)
            if arr_r is None:
                continue
            if pos_p and self._pair_conflicts(train_to_reroute, pos_r, train_with_priority, pos_p,
                                              arr_r, arr_p, trial, sp):
                continue
            cost = max(0, arr_r - arr_old)
            if best_arrival is None or arr_r < best_arrival:
                best_cost, best_route, best_arrival = cost, route, arr_r
        if best_route is None:
            return (float('inf'), original_route, [])
        return (best_cost, original_route, best_route)

    def enumerate_routes(self, start, target, start_direction) -> List[List[Tuple[int, int]]]:
        """
        Every Flatland-valid route from start (facing start_direction) to target
        that is at most ROUTE_SLACK cells longer than the shortest one, sorted
        by length (K42). No cell is visited twice. Results are cached per map.
        Routes are collected length by length (shortest first), so if ROUTE_CAP
        or ROUTE_NODE_BUDGET stops the search, only the longest routes are
        missing; self.last_route_search_truncated is then True.
        """
        grid = self.env.rail.grid
        key = (self._grid_key, tuple(start), start_direction, tuple(target), ROUTE_SLACK)
        if key in _ROUTE_CACHE:
            routes, self.last_route_search_truncated = _ROUTE_CACHE[key]
            return routes
        height, width = grid.shape
        offsets = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        start, target = tuple(start), tuple(target)

        # lower bound: cells to the target ignoring direction (admissible for pruning)
        dist = {target: 0}
        queue = deque([target])
        while queue:
            c = queue.popleft()
            for dr, dc in offsets:
                n = (c[0] + dr, c[1] + dc)
                if 0 <= n[0] < height and 0 <= n[1] < width and grid[n] != 0 and n not in dist:
                    dist[n] = dist[c] + 1
                    queue.append(n)
        if start not in dist:
            _ROUTE_CACHE[key] = ([], False)
            return []

        # shortest valid route length (BFS over (cell, direction) states)
        shortest = None
        queue = deque([(start, start_direction, 1)])
        seen = {(start, start_direction)}
        while queue and shortest is None:
            c, d, n_cells = queue.popleft()
            exits = self.rail_trans.get_transitions(grid[c], d)
            for e in range(4):
                if not exits[e]:
                    continue
                n = (c[0] + offsets[e][0], c[1] + offsets[e][1])
                if not (0 <= n[0] < height and 0 <= n[1] < width) or grid[n] == 0:
                    continue
                if n == target:
                    shortest = n_cells + 1
                    break
                if (n, e) not in seen:
                    seen.add((n, e))
                    queue.append((n, e, n_cells + 1))
        if shortest is None:
            _ROUTE_CACHE[key] = ([], False)
            return []
        limit = shortest + ROUTE_SLACK

        routes, budget = [], [ROUTE_NODE_BUDGET]
        path, on_path = [start], {start}
        level = [shortest]   # collect routes of exactly this many cells

        def dfs(c, d):
            if len(routes) >= ROUTE_CAP or budget[0] <= 0:
                return
            budget[0] -= 1
            exits = self.rail_trans.get_transitions(grid[c], d)
            for e in range(4):
                if not exits[e]:
                    continue
                n = (c[0] + offsets[e][0], c[1] + offsets[e][1])
                if not (0 <= n[0] < height and 0 <= n[1] < width) or grid[n] == 0 or n in on_path:
                    continue
                if n == target:
                    if len(path) + 1 == level[0]:
                        routes.append(path + [n])
                    continue
                if len(path) + 1 + dist.get(n, limit) > level[0]:
                    continue
                path.append(n)
                on_path.add(n)
                dfs(n, e)
                path.pop()
                on_path.discard(n)

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, limit + 1000))
        truncated = False
        try:
            for length in range(shortest, limit + 1):
                level[0] = length
                dfs(start, start_direction)
                if len(routes) >= ROUTE_CAP or budget[0] <= 0:
                    truncated = length < limit or budget[0] <= 0
                    break
        finally:
            sys.setrecursionlimit(old_limit)
        routes.sort(key=lambda r: (len(r), r))
        self.last_route_search_truncated = truncated
        _ROUTE_CACHE[key] = (routes, truncated)
        return routes

    def _hold_cell_penalty(
        self,
        hold_cell,
        hold_until: int,
        holding_train: int,
        timetable,
        projections: Dict,
    ) -> int:
        """
        Ranking penalty for a WAIT: HOLD_PENALTY_PER_TRAIN for every other train
        that is on the hold cell while the holding train waits there (K27).
        """
        if hold_cell is None:
            return 0
        sched = timetable.get_schedule(holding_train)
        if sched is None:
            return 0
        trial = copy.copy(sched)
        trial.holds = list(sched.get_holds())
        trial.add_hold(hold_cell, hold_until)
        pos_w, _ = self._project(trial, holding_train)
        window = {t for t, c in pos_w.items() if c == tuple(hold_cell)}
        penalty = 0
        for tid, proj in projections.items():
            if tid == holding_train or not proj:
                continue
            if any(proj.get(t) == tuple(hold_cell) or proj.get(t + 1) == tuple(hold_cell) for t in window):
                penalty += HOLD_PENALTY_PER_TRAIN
        return penalty

    # ---------- options ----------

    def _options_for(self, train, other, conflict, timetable, projections) -> List[Resolution]:
        out = []
        wait_cost, wait_until, wait_cell = self.calculate_wait_cost(train, other, conflict, timetable, projections)
        if wait_cost < float('inf'):
            out.append(Resolution(
                resolution_type=ResolutionType.WAIT, train_to_delay=train, delay_added=int(wait_cost),
                wait_until=wait_until, wait_at_cell=wait_cell, train_with_priority=other,
                rank_penalty=self._hold_cell_penalty(wait_cell, wait_until, train, timetable, projections),
            ))
        reroute_cost, original_route, new_route = self.calculate_reroute_option(train, other, timetable)
        if reroute_cost < float('inf') and new_route:
            out.append(Resolution(
                resolution_type=ResolutionType.REROUTE, train_to_delay=train, delay_added=int(reroute_cost),
                original_route=original_route, new_route=new_route, train_with_priority=other,
            ))
        return out

    def _priority_order(self, conflict, priorities):
        pa = priorities.get(conflict.train_a, 0)
        pb = priorities.get(conflict.train_b, 0)
        if pa >= pb:
            return conflict.train_b, conflict.train_a   # (lower priority, higher priority)
        return conflict.train_a, conflict.train_b

    def generate_all_options(
        self,
        conflict: Conflict,
        priorities: Dict[int, float],
        timetable,
        projections: Dict[int, Dict[int, Tuple[int, int]]]
    ) -> List[Resolution]:
        """
        All resolution options for a conflict: WAIT / REROUTE for the lower-priority
        train first, then for the other train. Each option carries an honest
        delay_added and a separate rank_penalty.
        """
        if timetable.get_schedule(conflict.train_a) is None or timetable.get_schedule(conflict.train_b) is None:
            return []
        low, high = self._priority_order(conflict, priorities)
        return (self._options_for(low, high, conflict, timetable, projections)
                + self._options_for(high, low, conflict, timetable, projections))

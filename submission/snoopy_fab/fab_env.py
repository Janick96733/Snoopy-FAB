"""
fab_env - Snoopy's decision loop on a FAB scenario (plan-import adapter, D83; no Qt, no training code).

A FAB scenario is a plain Flatland RailEnv without Snoopy's scenario facts. The adapter builds what the
trained model needs, exactly as SnoopyEnv does in training (scenarios.manager + snoopy.obs_builder):

  timetable      shortest valid route per train (core.map_loader.build_timetable_from_env); with
                 USE_SCENARIO_TIMES the departure is the scenario's earliest departure and the official
                 arrival its latest arrival, so Snoopy's "delay" is lateness against the FAB timetable
  train facts    not in FAB scenarios: train type from the maximum speed (SPEED_TYPES), passengers per type
                 (PASSENGERS), no connections
  decisions      earliest conflict -> 4 options (snoopy.action_mapper) -> input (build_context + build_obs,
                 RQ1 "minimal" variant) -> model picks a valid option -> applied; until no conflict is left,
                 the time budget is spent or the loop guard stops it

Limits (out of the training range): other maps and sizes, up to hundreds of conflicts per scenario
(training: up to 30), speeds below 1 and breakdowns (not planned for), default train facts.
"""

import time
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np

from core.map_loader import build_timetable_from_env, detect_junctions
from core.resolver import _resolve_spawn_conflicts
from core.train_info import TrainType, calculate_priority
from scenarios.manager import ScenarioManager
from snoopy.action_mapper import map_options
from snoopy.adapter import open_conflict_pairs
from snoopy.obs_builder import build_context, build_obs

# ---------------- toggles ----------------
USE_SCENARIO_TIMES = True      # departures / official arrivals from the FAB timetable (earliest / latest)
SPEED_TYPES = ((1.0, TrainType.PASSENGER_EXPRESS), (0.5, TrainType.PASSENGER_LOCAL), (0.0, TrainType.FREIGHT))
PASSENGERS = {TrainType.PASSENGER_EXPRESS: 200, TrainType.PASSENGER_LOCAL: 100,
              TrainType.FREIGHT: 0, TrainType.MAINTENANCE: 0}      # about the training averages
# -----------------------------------------


def build_plan(env) -> Tuple[object, Dict, Dict]:
    """Timetable, train infos and priorities for a FAB scenario (before any conflict is resolved)."""
    timetable, infos, priorities = build_timetable_from_env(env, {})
    for tid, s in timetable.schedules.items():
        agent = env.agents[tid]
        speed = float(agent.speed_counter.max_speed) if getattr(agent, "speed_counter", None) else 1.0
        ttype = next(t for lo, t in SPEED_TYPES if speed >= lo - 1e-9)
        info = infos[tid]
        info.train_type, info.passenger_count, info.speed = ttype, PASSENGERS[ttype], speed
        if USE_SCENARIO_TIMES:
            dep = getattr(agent, "earliest_departure", None)
            if dep is not None:
                s.planned_departure = max(int(dep), 1)
                s.planned_arrival = s.planned_departure + len(s.route)
            late = getattr(agent, "latest_arrival", None)
            s.original_planned_arrival = int(late) if late is not None else s.planned_arrival
        priorities[tid] = calculate_priority(info)
    timetable.priorities = priorities
    return timetable, infos, priorities


def _manager(env, timetable, infos, priorities) -> ScenarioManager:
    mgr = ScenarioManager(env, {}, detect_junctions(env))
    mgr.timetable, mgr.train_infos, mgr.priorities = timetable, infos, priorities
    mgr.scenario = SimpleNamespace(context=None, description="FAB scenario")
    mgr.last_result, mgr._conflict_offers, mgr._route_history = None, {}, {}
    return mgr


def resolve_with_model(env, timetable, infos, priorities, model, goal_w, time_budget: float,
                       max_decisions: int) -> Dict:
    """Snoopy's model resolves the conflicts one by one (in place). Returns counts and why it stopped:
    'done' (no conflict left), 'budget', 'cap', 'unsolvable' (no option: loop guard)."""
    t0 = time.time()
    _resolve_spawn_conflicts(timetable, priorities)          # same pre-pass as the default solver
    mgr = _manager(env, timetable, infos, priorities)
    junctions = mgr.junctions
    n, status = 0, "done"
    while True:
        conflict, options = mgr.get_next_conflict_and_options()
        if conflict is None:
            break
        if not options:
            status = "unsolvable"
            break
        if n >= max_decisions:
            status = "cap"
            break
        if time.time() - t0 > time_budget:
            status = "budget"
            break
        table = map_options(mgr.timetable, conflict, options)
        mask = np.asarray(table.mask, dtype=bool)
        if not mask.any():
            status = "unsolvable"
            break
        ctx = build_context(mgr.timetable, infos, priorities, conflict, table.train_a, table.train_b, junctions,
                            len(open_conflict_pairs(mgr.timetable)), n, None, goal_w)
        obs = build_obs(model.obs_variant, ctx, table, None)
        a = model.act(obs, mask)
        mgr.apply_resolution_option(table.slots[a])
        n += 1
    return dict(decisions=n, status=status, seconds=time.time() - t0)

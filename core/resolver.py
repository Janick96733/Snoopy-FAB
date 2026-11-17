"""
resolver - automatic conflict resolution (default policy, R1).

Fixed: K15 earliest conflict first, K22 no route replacement after resolving,
K23 verifier-only conflicts are resolved too, K24 attempt keys include the
conflict pair and rejected_resolutions accepts IDs and tuples, K25 one apply
function, K29 one CostCalculator per call.
"""

from typing import Dict, List
from dataclasses import dataclass

from core.timetable import Timetable
from core.conflict import (ConflictDetector, ResolutionGenerator, ResolutionType,
                           Conflict, apply_resolution)
from core.projection import project_schedule
from core.cost import CostCalculator, get_priority_focused_weights
from core.safety import SafetyVerifier
from core.map_loader import compute_route_bfs
from core.log import get_logger

log = get_logger(__name__)


@dataclass
class ResolutionResult:
    """Result of conflict resolution process."""
    success: bool
    iterations: int
    resolutions_applied: int
    remaining_violations: int
    resolution_chain: List[dict]
    final_timetable: Timetable


def _resolve_spawn_conflicts(timetable, priorities: Dict[int, float]):
    """Pre-pass: push back the lower-priority train of conflicts in steps 1-3 by 3 steps."""
    verifier = SafetyVerifier(timetable, max_steps=10)  # Only check early steps
    _, violations = verifier.verify_safety(verbose=False)

    # Find pairs with very early conflicts (steps 1-3 = spawn zone)
    early_pairs = set()
    for v in violations:
        if v.timestep <= 3:
            pair = (min(v.train_a, v.train_b), max(v.train_a, v.train_b))
            early_pairs.add(pair)

    if not early_pairs:
        return 0

    adjustments = 0
    for pair in early_pairs:
        a, b = pair
        pri_a = priorities.get(a, 1.0)
        pri_b = priorities.get(b, 1.0)

        # Delay the lower priority train
        train_to_delay = b if pri_a >= pri_b else a
        schedule = timetable.get_schedule(train_to_delay)

        # Push departure back by 3 steps
        delay = 3
        schedule.planned_departure += delay
        schedule.planned_arrival += delay
        holds = schedule.get_holds()
        if holds:
            schedule.holds = [(c, u + delay) for c, u in holds]
            schedule._sync_legacy_hold()

        adjustments += 1
        log.debug("Spawn conflict %d vs %d: Train %d departs %d later (step %d)",
                  a, b, train_to_delay, delay, schedule.planned_departure)

    return adjustments


def generate_resolution_id(option, conflict=None) -> str:
    """
    Generate a stable, human-readable ID for a resolution option.

    IDs are content-based so they remain consistent across re-runs:
      WAIT:    WAIT_T{id}_at_({r},{c})
      REROUTE: REROUTE_T{id}_len{n}_h{hash6}

    Use these IDs in scenario 'rejected_resolutions' sets to block
    specific options without affecting others.
    """
    tid = option.train_to_delay
    if option.resolution_type == ResolutionType.WAIT:
        cell = option.wait_at_cell
        if cell:
            return f"WAIT_T{tid}_at_({cell[0]},{cell[1]})"
        elif conflict:
            return f"WAIT_T{tid}_at_({conflict.cell[0]},{conflict.cell[1]})"
        return f"WAIT_T{tid}"
    else:
        route = option.new_route or []
        h = format(abs(hash(tuple(route))) % 0xFFFFFF, '06X')
        return f"REROUTE_T{tid}_len{len(route)}_h{h}"


def _is_rejected(rejected, pair, option, rid) -> bool:
    """
    `rejected` may hold string IDs (generate_resolution_id) or legacy tuples
    (train_a, train_b, 'wait'|'reroute', route_hash) as documented (K24).
    """
    if not rejected:
        return False
    if rid in rejected:
        return True
    rtype = option.resolution_type.value
    rhash = hash(tuple(option.new_route)) if option.new_route else 0
    return (pair[0], pair[1], rtype, rhash) in rejected


def _all_conflicts(env, timetable):
    """
    Union of ConflictDetector and SafetyVerifier conflicts, earliest first (K15, K23).
    Returns (conflicts, projections).
    """
    active_ids = set(timetable.schedules.keys())
    detected, projections = ConflictDetector(env, timetable).detect_conflicts(0)
    conflicts = [c for c in detected if c.train_a in active_ids and c.train_b in active_ids]
    known = {(min(c.train_a, c.train_b), max(c.train_a, c.train_b), c.timestep) for c in conflicts}
    _, violations = SafetyVerifier(timetable).verify_safety(verbose=False)
    for v in violations:
        key = (min(v.train_a, v.train_b), max(v.train_a, v.train_b), v.timestep)
        if key not in known:
            conflicts.append(Conflict(train_a=key[0], train_b=key[1], cell=v.position,
                                      timestep=v.timestep, kind=v.violation_type))
            known.add(key)
    conflicts.sort(key=lambda c: (c.timestep, min(c.train_a, c.train_b), max(c.train_a, c.train_b)))
    return conflicts, projections


def resolve_all_conflicts_safe(
    env,
    timetable,
    priorities,
    train_infos=None,
    max_iterations=50,
    stagger_spawn=True,
    rejected_resolutions=None,
):
    """
    Resolve all conflicts of a timetable (automatic default policy, R1).

    Loop: all conflicts (detector + verifier) -> earliest conflict first ->
    all options -> ranked by CostCalculator -> apply the best untried option
    with apply_resolution() -> repeat.

    rejected_resolutions: optional set of options to skip. Accepts string IDs from
    generate_resolution_id() or tuples (train_a, train_b, 'wait'|'reroute', route_hash)
    with train_a < train_b and route_hash = hash(tuple(new_route)) or 0 for waits.
    """
    resolution_chain = []
    iteration = 0
    rejected = set(rejected_resolutions) if rejected_resolutions else set()
    attempted = set()

    if stagger_spawn:
        spawn_fixes = _resolve_spawn_conflicts(timetable, priorities)
        log.debug("Spawn pre-pass: %d departure(s) staggered", spawn_fixes)

    # Direction fix on the INITIAL routes only (rerouted routes are generated
    # with the correct start direction, K22/K34).
    _fix_initial_route_directions(env, timetable)

    calculator = CostCalculator(env, timetable, weights=get_priority_focused_weights())
    generator = ResolutionGenerator(env)

    while iteration < max_iterations:
        iteration += 1
        conflicts, projections = _all_conflicts(env, timetable)
        if not conflicts:
            log.debug("All conflicts resolved after %d iterations", iteration - 1)
            break
        log.debug("Iteration %d: %d conflicts", iteration, len(conflicts))

        resolved_this_iteration = False
        seen_pairs = set()
        for conflict in conflicts:
            pair = (min(conflict.train_a, conflict.train_b), max(conflict.train_a, conflict.train_b))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            options = generator.generate_all_options(conflict, priorities, timetable, projections)
            if not options:
                continue
            ranked = calculator.compare_options(options, projections)
            for option, cost, _ in ranked:
                rid = generate_resolution_id(option, conflict)
                key = (pair, rid, option.wait_until)
                if key in attempted or _is_rejected(rejected, pair, option, rid):
                    continue
                schedule = timetable.get_schedule(option.train_to_delay)
                old_route_len = len(schedule.route)
                apply_resolution(timetable, option, env)
                attempted.add(key)
                train_name = train_infos[option.train_to_delay].name if train_infos else f"Train {option.train_to_delay}"
                resolution_chain.append({
                    'iteration': iteration,
                    'train': option.train_to_delay,
                    'train_name': train_name,
                    'type': option.resolution_type.value,
                    'delay': option.delay_added,
                    'conflict_cell': conflict.cell,
                    'conflict_pair': pair,
                    'conflict_step': conflict.timestep,
                    'old_route_len': old_route_len,
                    'new_route_len': len(schedule.route),
                })
                log.debug("Train %d vs %d at %s, step %d (%s) -> %s %s (+%d) [%s]",
                          pair[0], pair[1], conflict.cell, conflict.timestep, conflict.kind,
                          option.resolution_type.value.upper(), train_name, option.delay_added, rid)
                resolved_this_iteration = True
                break
            if resolved_this_iteration:
                break

        if not resolved_this_iteration:
            log.warning("No more resolution options; unresolved pairs: %s", sorted(seen_pairs)[:5])
            break

    is_safe, final_violations = SafetyVerifier(timetable).verify_safety(verbose=False)
    log.debug("Iterations: %d, resolutions: %d, safe: %s", iteration, len(resolution_chain), is_safe)
    if not is_safe:
        log.warning("Unresolved: %s", "; ".join(str(v) for v in final_violations[:5]))

    return ResolutionResult(
        success=is_safe,
        iterations=iteration,
        resolutions_applied=len(resolution_chain),
        remaining_violations=0 if is_safe else len(final_violations),
        resolution_chain=resolution_chain,
        final_timetable=timetable,
    )


def _fix_initial_route_directions(env, timetable):
    """
    Pre-pass on the initial routes: if a route's first move does not match the
    agent's initial direction, recompute it with the correct start direction.
    The corrected route becomes the plan (original_planned_arrival updated too).
    Not used after resolving any more (K22).
    """
    DELTA_TO_DIR = {(-1, 0): 0, (0, 1): 1, (1, 0): 2, (0, -1): 3}
    DIR_NAMES = {0: "N", 1: "E", 2: "S", 3: "W"}
    fixed = 0
    for agent_id, schedule in timetable.schedules.items():
        agent = env.agents[agent_id]
        if agent.position is not None or not schedule.route or len(schedule.route) < 2:
            continue
        if schedule.was_rerouted:
            continue
        init_dir = int(agent.initial_direction)
        r0, r1 = schedule.route[0], schedule.route[1]
        route_dir = DELTA_TO_DIR.get((r1[0] - r0[0], r1[1] - r0[1]))
        if route_dir is None or route_dir == init_dir:
            continue
        new_route = compute_route_bfs(env, tuple(schedule.route[0]), tuple(agent.target),
                                      use_transitions=True, start_direction=init_dir)
        if new_route:
            old_len = len(schedule.route)
            schedule.route = new_route
            schedule.drop_holds_not_on_route()
            _, arrival = project_schedule(schedule, 0, agent)
            schedule.planned_arrival = arrival
            schedule.original_planned_arrival = arrival
            fixed += 1
            log.debug("Train %d: route starts %s but initial_dir=%s - recomputed (%d -> %d cells)",
                      agent_id, DIR_NAMES[route_dir], DIR_NAMES[init_dir], old_len, len(new_route))
        else:
            log.warning("Train %d: no route found with initial_dir=%s", agent_id, DIR_NAMES[init_dir])

"""
adapter - the only module in snoopy/ that imports core/ (separation of concerns).

Gives snoopy/ access to: map loading, projection and conflict rules, applying an
option, and the default solver (for the oracle and "resolve rest").
"""

from core.map_loader import load_flatland_env                                   # noqa: F401
from core.projection import (project_schedule, project_timetable,               # noqa: F401
                             arrival_entries, find_conflicts, conflict_pairs)
from core.conflict import apply_resolution, ResolutionType                      # noqa: F401
from core.conflict import ConflictDetector, ResolutionGenerator                 # noqa: F401  (replan, D74)
from core.resolver import resolve_all_conflicts_safe                            # noqa: F401
from core.dispatcher import TimetableDispatcher                                 # noqa: F401


def finish_with_default_solver(env, timetable, priorities, train_infos) -> bool:
    """Resolve all remaining conflicts with the default solver (in place). True = success."""
    result = resolve_all_conflicts_safe(env, timetable, priorities, train_infos,
                                        max_iterations=200, stagger_spawn=False)
    return bool(result.success)


def open_conflict_pairs(timetable) -> set:
    """Conflicting train pairs in the current plan (projection incl. target entry)."""
    positions, arrivals = project_timetable(timetable)
    return conflict_pairs(find_conflicts(positions, entries=arrival_entries(timetable, arrivals)))


def execute_in_flatland(mgr, max_steps: int = 600) -> int:
    """Run the manager's current timetable in Flatland (sets schedule.actual_arrival).
    Returns the last step. Used for evaluation only, never during training."""
    mgr.prepare_run()
    disp = TimetableDispatcher(mgr.env, mgr.timetable, train_infos=mgr.train_infos)
    disp.reset()
    n = len(mgr.timetable.schedules)
    for step in range(1, max_steps + 1):
        _, _, dones, _ = mgr.env.step(disp.get_actions(step))
        disp.record_arrivals(step)
        if sum(1 for s in mgr.timetable.schedules.values() if s.actual_arrival is not None) >= n:
            return step
        if dones.get("__all__"):          # Flatland episode limit (e.g. a deadlock after an unsolvable plan)
            return step
    return max_steps

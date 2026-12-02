"""
replan - conflicts and options from the state at step `now` (K41 replanning, D74).

Because the projection is exact (plan = run, D21), the plan says where every train is at step `now`. PlanState
turns that into env-like agents (position, direction, done), so the core's detector and option generator, which
already support a current step and agents under way, work from `now`: conflicts only from `now` on, holds only
on cells not yet passed (or the current cell), reroutes keep the part already driven. Used by the env after a
delay (snoopy/env.py); the same mechanism replans a live Flatland run (FAB, Phase 6).
"""

from types import SimpleNamespace

from snoopy.adapter import ConflictDetector, ResolutionGenerator, project_schedule

DELTA_TO_DIR = {(-1, 0): 0, (0, 1): 1, (1, 0): 2, (0, -1): 3}


class PlanState:
    """Env-like view of the plan at step `now` (agents with position, direction, state; the env's rail)."""

    def __init__(self, env, timetable, now: int):
        self.rail = env.rail
        self.now = now
        self.agents = []
        for i, a in enumerate(env.agents):
            s = timetable.get_schedule(i)
            pos, direction, state = None, a.initial_direction, "WAITING"
            if s is not None:
                positions, arrival = project_schedule(s)
                if arrival is not None and now >= arrival:
                    state = "DONE"
                elif now in positions:
                    pos, state = positions[now], "MOVING"
                    route = [tuple(c) for c in s.route]
                    k = route.index(tuple(pos))
                    if k > 0:
                        direction = DELTA_TO_DIR[(route[k][0] - route[k - 1][0], route[k][1] - route[k - 1][1])]
            self.agents.append(SimpleNamespace(position=pos, direction=direction, initial_position=a.initial_position,
                                               initial_direction=a.initial_direction, target=a.target,
                                               state=SimpleNamespace(name=state)))

    def get_num_agents(self) -> int:
        return len(self.agents)


def next_conflict_and_options(mgr, now: int):
    """Like ScenarioManager.get_next_conflict_and_options, but from the state at step `now` (same loop guard
    and reroute tabu)."""
    from scenarios.manager import MAX_SAME_CONFLICT
    state = PlanState(mgr.env, mgr.timetable, now)
    conflicts, projections = ConflictDetector(state, mgr.timetable).detect_conflicts(now)
    active = set(mgr.timetable.schedules)
    conflict = next((c for c in conflicts if c.train_a in active and c.train_b in active), None)
    if conflict is None:
        return None, []
    key = (min(conflict.train_a, conflict.train_b), max(conflict.train_a, conflict.train_b), tuple(conflict.cell))
    mgr._conflict_offers[key] = mgr._conflict_offers.get(key, 0) + 1
    if mgr._conflict_offers[key] > MAX_SAME_CONFLICT:
        return conflict, []
    options = ResolutionGenerator(state, now).generate_all_options(conflict, mgr.priorities, mgr.timetable,
                                                                    projections)
    options = [o for o in options if not mgr._is_tabu(o)]
    return conflict, sorted(options, key=lambda o: (o.delay_added, o.rank_penalty))

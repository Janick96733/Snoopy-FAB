"""
manager - ScenarioManager: loads a generated scenario into the env, optionally
resolves it, and offers the manual-decision hook (next conflict + options,
apply an option) used later by Snoopy and by a manual mode in the GUI.

K10 loop guard and earliest-first conflict; K25 one apply function;
K33 env episode limit follows the timetable.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from core.map_loader import build_timetable_from_env
from core.resolver import resolve_all_conflicts_safe, ResolutionResult
from core.timetable import Timetable
from core.log import get_logger
from scenarios.generator import SCENARIO_TYPES, Scenario, build_scenario

log = get_logger(__name__)

# Same conflict (pair + cell) offered more often than this -> treated as unsolvable (K10)
MAX_SAME_CONFLICT = 3
# Extra steps on top of the latest planned arrival for the Flatland episode limit (K33)
EPISODE_MARGIN = 100


class ScenarioManager:
    def __init__(self, env, stations: Dict, junctions: List):
        self.env = env
        self.stations = stations
        self.junctions = junctions
        self.base_timetable, self.base_infos, _ = build_timetable_from_env(env, stations)

        self.scenario: Optional[Scenario] = None
        self.timetable: Optional[Timetable] = None
        self.train_infos: Dict = {}
        self.priorities: Dict = {}
        self.last_result: Optional[ResolutionResult] = None
        self._conflict_offers: Dict = {}
        self._route_history: Dict = {}     # train -> routes it has used (K46 reroute tabu)

    @staticmethod
    def scenario_types() -> Dict[str, str]:
        return dict(SCENARIO_TYPES)

    def load(self, kind: str, seed: int, resolve: bool = True, cache=None
             ) -> Tuple[Timetable, Dict, Dict, Optional[ResolutionResult]]:
        """
        Build scenario (kind, seed), reset the env, sync departures and, if
        resolve is True, resolve all conflicts with the default policy.
        cache: optional scenarios.cache.ScenarioCache; a cached scenario is used as is (D60).
        """
        cached = cache.get(kind, seed) if cache is not None else None
        self.scenario = cached if cached is not None else build_scenario(
            kind, seed, self.base_timetable, self.base_infos, check=self.is_solvable)
        self.timetable = self.scenario.timetable
        self.train_infos = self.scenario.train_infos
        self.priorities = self.scenario.priorities
        self.last_result = None
        self._conflict_offers = {}
        self._route_history = {}

        self.env.reset()
        self._sync_env_departures(self.timetable)
        if resolve:
            self.last_result = resolve_all_conflicts_safe(
                self.env, self.timetable, self.priorities, self.train_infos,
                max_iterations=200, stagger_spawn=False)
            self._sync_env_departures(self.timetable)
        return self.timetable, self.train_infos, self.priorities, self.last_result

    def is_solvable(self, timetable: Timetable, infos: Dict, priorities: Dict) -> bool:
        """D12: the default solver resolves every conflict (checked on a copy)."""
        import copy
        tt = copy.deepcopy(timetable)
        self.env.reset()
        self._sync_env_departures(tt)
        result = resolve_all_conflicts_safe(self.env, tt, priorities, infos,
                                            max_iterations=200, stagger_spawn=False)
        return bool(result.success)

    # ── manual decision hook ──────────────────────────────────────────────

    def get_next_conflict_and_options(self):
        """
        Earliest conflict (K15) and its resolution options, sorted by delay_added.
        Returns (None, []) if the timetable is clean. If the same conflict (pair + cell)
        was offered more than MAX_SAME_CONFLICT times, options is [] (unsolvable, K10).
        """
        from core.conflict import ConflictDetector, ResolutionGenerator
        if self.timetable is None:
            return None, []
        conflicts, projections = ConflictDetector(self.env, self.timetable).detect_conflicts(0)
        active = set(self.timetable.schedules.keys())
        conflict = next((c for c in conflicts if c.train_a in active and c.train_b in active), None)
        if conflict is None:
            return None, []
        key = (min(conflict.train_a, conflict.train_b), max(conflict.train_a, conflict.train_b),
               tuple(conflict.cell))
        self._conflict_offers[key] = self._conflict_offers.get(key, 0) + 1
        if self._conflict_offers[key] > MAX_SAME_CONFLICT:
            return conflict, []
        options = ResolutionGenerator(self.env).generate_all_options(
            conflict, self.priorities, self.timetable, projections)
        options = [o for o in options if not self._is_tabu(o)]
        return conflict, sorted(options, key=lambda o: (o.delay_added, o.rank_penalty))

    def _is_tabu(self, option) -> bool:
        """K46: no REROUTE back onto a route the train already left in this scenario
        (otherwise two trains can swap routes back and forth until the loop guard fires)."""
        from core.conflict import ResolutionType
        if option.resolution_type != ResolutionType.REROUTE or not option.new_route:
            return False
        return tuple(map(tuple, option.new_route)) in self._route_history.get(option.train_to_delay, set())

    def apply_resolution_option(self, option) -> None:
        """Apply a chosen resolution option to the active timetable (K25)."""
        from core.conflict import apply_resolution, ResolutionType
        if option.resolution_type == ResolutionType.REROUTE:
            old = self.timetable.get_schedule(option.train_to_delay).route
            self._route_history.setdefault(option.train_to_delay, set()).add(tuple(map(tuple, old)))
        apply_resolution(self.timetable, option, self.env)

    def default_choice(self, options):
        """The option the default solver's cost ranking would pick (R1)."""
        from core.conflict import ConflictDetector
        from core.cost import CostCalculator, get_priority_focused_weights
        if not options:
            return None
        _, projections = ConflictDetector(self.env, self.timetable).detect_conflicts(0)
        calc = CostCalculator(self.env, self.timetable, weights=get_priority_focused_weights())
        ranked = calc.compare_options(list(options), projections)
        return ranked[0][0] if ranked else options[0]

    def resolve_rest(self) -> ResolutionResult:
        """Resolve all remaining conflicts with the default solver (in place)."""
        return resolve_all_conflicts_safe(self.env, self.timetable, self.priorities, self.train_infos,
                                          max_iterations=200, stagger_spawn=False)

    def snapshot(self):
        """State for undo: timetable copy + loop-guard counters."""
        import copy
        return (copy.deepcopy(self.timetable), dict(self._conflict_offers),
                {t: set(r) for t, r in self._route_history.items()})

    def restore(self, state) -> None:
        self.timetable, self._conflict_offers = state[0], dict(state[1])
        self._route_history = {t: set(r) for t, r in state[2].items()} if len(state) > 2 else {}

    def prepare_run(self) -> None:
        """Reset the env and sync departures/episode limit to the current timetable before a run."""
        self.env.reset()
        self._sync_env_departures(self.timetable)

    # ── internals ─────────────────────────────────────────────────────────

    def _sync_env_departures(self, timetable: Timetable):
        """Write planned departures into the env (own experiments only; not possible in FAB)."""
        latest = max((s.planned_arrival for s in timetable.schedules.values()), default=0)
        self.env._max_episode_steps = max(getattr(self.env, '_max_episode_steps', 0) or 0,
                                          latest + EPISODE_MARGIN)
        for agent_id, agent in enumerate(self.env.agents):
            schedule = timetable.schedules.get(agent_id)
            dep = schedule.planned_departure if schedule else 9999
            if hasattr(agent, 'earliest_departure'):
                agent.earliest_departure = dep
            if getattr(self.env, 'timetable', None) is not None:
                try:
                    self.env.timetable.earliest_departures[agent_id][0] = dep
                except Exception:
                    pass

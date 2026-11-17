"""
policy - Snoopy as a Flatland RailEnvPolicy for FAB (stage 1).

At the first step of an episode (or when the env object / step counter shows a new episode):
  build a timetable from env.agents (shortest valid routes, core.map_loader), resolve all conflicts
  with the automatic rule R1 (core.resolver), start the TimetableDispatcher (core.dispatcher).
Every step: the dispatcher's actions (it follows the plan, waits when a cell is occupied, yields by
priority). Speeds < 1, breakdowns and the scenario's own departure times are not planned for; the
dispatcher reacts to the real positions.

Safety nets (a run must never crash): planning time budget (PLAN_MAX_ITERATIONS), and on any error
the policy falls back to "go forward" (MOVE_FORWARD) so trains still try to reach their targets.
"""

import logging
import time
from typing import Any, Dict, List

from flatland.envs.RailEnvPolicy import RailEnvPolicy

# ---------------- toggles ----------------
PLAN_MAX_ITERATIONS = 200      # conflict-resolution iterations (R1); unresolved conflicts are left to the dispatcher
FALLBACK_ACTION = 2            # MOVE_FORWARD if planning or dispatching fails
LOG_LEVEL = logging.WARNING
# -----------------------------------------

logging.getLogger("core").setLevel(LOG_LEVEL)
log = logging.getLogger("snoopy_fab")
log.setLevel(logging.INFO)


class SnoopyFabPolicy(RailEnvPolicy):
    def __init__(self):
        super().__init__()
        self._env_id = None
        self._last_step = None
        self._dispatcher = None
        self._failed = False

    # one episode = one env object stepping forward from 0
    def _new_episode(self, env) -> bool:
        step = env._elapsed_steps
        return (id(env) != self._env_id) or (self._last_step is None) or (step < self._last_step)

    def _plan(self, env):
        from core.map_loader import build_timetable_from_env
        from core.resolver import resolve_all_conflicts_safe
        from core.dispatcher import TimetableDispatcher
        t0 = time.time()
        self._env_id, self._dispatcher, self._failed = id(env), None, False
        try:
            timetable, infos, priorities = build_timetable_from_env(env, {})
            res = resolve_all_conflicts_safe(env, timetable, priorities, infos, max_iterations=PLAN_MAX_ITERATIONS)
            self._dispatcher = TimetableDispatcher(env, res.final_timetable, train_infos=infos)
            log.info("planned %d trains in %.1fs: %d resolutions, safe=%s", len(timetable.schedules),
                     time.time() - t0, res.resolutions_applied, res.success)
        except Exception as e:                              # noqa: BLE001 - must never crash the run
            self._failed = True
            log.exception("planning failed, falling back to MOVE_FORWARD: %s", e)

    def act_many(self, handles: List[int], observations: List[Any], **kwargs) -> Dict[int, int]:
        env = observations[0] if observations else None
        if env is None or not hasattr(env, "agents"):
            return {h: FALLBACK_ACTION for h in handles}
        if self._new_episode(env):
            self._plan(env)
        step = env._elapsed_steps
        self._last_step = step
        if self._failed or self._dispatcher is None:
            return {h: FALLBACK_ACTION for h in handles}
        try:
            actions = self._dispatcher.get_actions(step)
        except Exception as e:                              # noqa: BLE001
            log.exception("dispatcher failed at step %d, falling back: %s", step, e)
            self._failed = True
            return {h: FALLBACK_ACTION for h in handles}
        return {h: int(actions.get(h, 0)) for h in handles}

    def act(self, observation: Any, **kwargs):
        raise NotImplementedError("SnoopyFabPolicy plans for all trains together: use act_many")

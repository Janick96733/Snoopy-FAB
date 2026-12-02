"""
policy - Snoopy as a Flatland RailEnvPolicy for FAB.

At the first step of an episode (or when the env object / step counter shows a new episode):
  1. plan: timetable from env.agents (submission/snoopy_fab/fab_env.py: routes, FAB departure / arrival
     times, train facts from speeds)
  2. resolve conflicts: USE_MODEL = True -> Snoopy's trained model decides each conflict (goal GOAL), the
     default solver (rule R1) resolves whatever is left after the time budget / cap; USE_MODEL = False ->
     rule R1 only (stage 1)
  3. start the TimetableDispatcher
Every step: the dispatcher's actions (it follows the plan, waits when a cell is occupied, yields by
priority). Speeds < 1 and breakdowns are not planned for; the dispatcher reacts to the real positions.

Safety nets (a run must never crash): model loading or a model step fails -> R1 for the rest; planning
fails -> MOVE_FORWARD; dispatcher fails -> MOVE_FORWARD.
"""

import logging
import os
import time
from typing import Any, Dict, List

from flatland.envs.RailEnvPolicy import RailEnvPolicy

# ---------------- toggles ----------------
USE_MODEL = True               # True: Snoopy's PPO model decides conflicts; False: rule R1 (stage 1)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "best_model.zip")   # RQ1 final model (s0)
GOAL = "punctuality"           # goal preset for the model (FAB measures punctuality); or delay / passenger / balanced
MODEL_TIME_BUDGET = 600        # seconds per scenario for the model's decisions; R1 resolves the rest
MODEL_MAX_DECISIONS = 3000     # decision cap per scenario (training: up to 30)
PLAN_MAX_ITERATIONS = 200      # R1 iterations (stage 1 / rest after the model)
FALLBACK_ACTION = 2            # MOVE_FORWARD if planning or dispatching fails
# -----------------------------------------

log = logging.getLogger("snoopy_fab")
log.setLevel(logging.INFO)
if not log.handlers:
    log.addHandler(logging.StreamHandler())
logging.getLogger("core").setLevel(logging.WARNING)
logging.getLogger("snoopy").setLevel(logging.WARNING)


class SnoopyFabPolicy(RailEnvPolicy):
    def __init__(self):
        super().__init__()
        self._env_id = None
        self._last_step = None
        self._dispatcher = None
        self._failed = False
        self._model = None
        self._model_error = None
        self.last_plan = {}                       # what the last planning did (for logs and tests)

    def _get_model(self):
        if self._model is None and self._model_error is None:
            try:
                from snoopy.ppo_policy import SnoopyPolicy
                self._model = SnoopyPolicy(MODEL_PATH)
            except Exception as e:                  # noqa: BLE001 - fall back to R1
                self._model_error = e
                log.exception("Snoopy model not available, using rule R1: %s", e)
        return self._model

    # one episode = one env object stepping forward from 0
    def _new_episode(self, env) -> bool:
        step = env._elapsed_steps
        return (id(env) != self._env_id) or (self._last_step is None) or (step < self._last_step)

    def _plan(self, env):
        from core.resolver import resolve_all_conflicts_safe
        from core.dispatcher import TimetableDispatcher
        from submission.snoopy_fab import fab_env
        t0 = time.time()
        self._env_id, self._dispatcher, self._failed = id(env), None, False
        try:
            timetable, infos, priorities = fab_env.build_plan(env)
            plan = dict(trains=len(timetable.schedules), model_decisions=0, model_status="off")
            model = self._get_model() if USE_MODEL else None
            if model is not None:
                from snoopy import config as C
                try:
                    r = fab_env.resolve_with_model(env, timetable, infos, priorities, model, C.GOAL_PRESETS[GOAL],
                                                   MODEL_TIME_BUDGET, MODEL_MAX_DECISIONS)
                    plan.update(model_decisions=r["decisions"], model_status=r["status"],
                                model_seconds=round(r["seconds"], 1))
                except Exception as e:              # noqa: BLE001 - R1 does the rest
                    plan["model_status"] = f"error: {e}"
                    log.exception("model resolution failed, R1 resolves the rest: %s", e)
            res = resolve_all_conflicts_safe(env, timetable, priorities, infos, max_iterations=PLAN_MAX_ITERATIONS,
                                             stagger_spawn=(model is None))
            plan.update(r1_decisions=res.resolutions_applied, safe=bool(res.success),
                        seconds=round(time.time() - t0, 1))
            self._dispatcher = TimetableDispatcher(env, res.final_timetable, train_infos=infos)
            self.last_plan = plan
            log.info("Snoopy plan: %s", plan)
        except Exception as e:                      # noqa: BLE001 - must never crash the run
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
        except Exception as e:                      # noqa: BLE001
            log.exception("dispatcher failed at step %d, falling back: %s", step, e)
            self._failed = True
            return {h: FALLBACK_ACTION for h in handles}
        return {h: int(actions.get(h, 0)) for h in handles}

    def act(self, observation: Any, **kwargs):
        raise NotImplementedError("SnoopyFabPolicy plans for all trains together: use act_many")

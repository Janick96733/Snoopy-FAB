"""
env - Gymnasium environment: one step = one conflict decision (D44, D47).

reset(seed)   build the scenario (stage_b, seed), draw a goal, return the first conflict.
step(action)  apply the option in that slot (0 WAIT_A, 1 WAIT_B, 2 REROUTE_A, 3 REROUTE_B),
              reward r = -w . delta(plan metrics) / scales, then go to the next conflict.
action_masks() valid slots, the format MaskablePPO (sb3-contrib) expects.

Episode end: no conflict left (terminated); no valid option for the next conflict
(terminated, -penalty); decision cap (truncated, -penalty); invalid action (terminated,
-penalty, plan unchanged). The plan is never executed in Flatland here; evaluation runs
it separately (Phase 4e).

reset() options: {"scenario_seed": int, "goal": preset name or weights}. Without a
scenario seed, one is drawn from the split's seed range.

Training (no scenario_seed / goal in the options): scenario seeds come from the training pool
(config.TRAIN_POOL) and each scenario is played PAIRED_GOALS times in a row, every time with a
different goal (D61), so a batch contains the same situations under different goals.
Scenarios are read from the scenario cache when it is valid (D60), else built.

holdout (T1.4): name from snoopy/holdout.py. Decisions in that situation are resolved by the
default solver inside the env and never shown to the policy; their metric changes are added
to the reward of the policy's previous decision (rewards still telescope from the first
decision the policy sees). Without a holdout nothing changes.

Style (RQ2 Study 2, D69; all off by default, then the env is exactly the RQ1 env):
  obs_variant "style"  input with train types, local option facts and theta (snoopy/obs_builder.py)
  theta                None = zeros (no personal style), "random" = drawn per episode
                       (snoopy/style.draw_theta), or a fixed vector (option 2); reset() option
                       {"theta": vector} overrides it for one episode
  style_beta           reward += style_beta * theta . style terms of the chosen option (default
                       config.STYLE["beta"] for the "style" variant, else 0)
info["theta"], info["style_reward"] report it.

Disruptions (D74, T1.8 part B; off by default, then the env is exactly the env without them):
  disruptions          None = config.DISRUPTIONS["enabled"], True = on with config.DISRUPTIONS, False = off,
                       or a dict (prob, minutes). Delays are drawn per scenario seed (snoopy/disruption.py).
  Conflicts known at the start are decided as before (planning time). When none is left, the clock jumps to
  the next delay: it is written into the plan as a hold, and the conflicts it causes are found and their options
  generated from the state at that step (snoopy/replan.py, K41): holds only where a train still is or has not yet
  been, reroutes from its current cell. Options that would still change the past are masked (snoopy/timing.py,
  safety net). No open option = unsolvable.
  The metric change caused by a delay itself is not part of any reward. info: n_disruptions, disruption_minutes.
"""

import time
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from snoopy import config as C
from snoopy.action_mapper import map_options, SLOT_NAMES, N_ACTIONS
from snoopy.adapter import load_flatland_env, open_conflict_pairs
from snoopy.holdout import HOLDOUTS
from snoopy.metrics import plan_metrics, delta, reward, METRIC_NAMES
from snoopy.obs_builder import build_context, build_obs, OBS_SIZE
from snoopy import style as ST
from snoopy import disruption as DS
from snoopy.replan import next_conflict_and_options
from snoopy.timing import open_mask
from scenarios.cache import open_cache
from scenarios.manager import ScenarioManager


MAX_AUTO_RESOLVE = 200     # guard for the holdout loop


class SnoopyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, split: str = "train", obs_variant: str = None, map_path: str = None,
                 logger=None, policy_name: str = "unknown", preset_prob: float = None,
                 holdout: Optional[str] = None, paired_goals: Optional[int] = None,
                 scenario_kind: Optional[str] = None, theta=None, style_beta: Optional[float] = None,
                 style_cfg: Optional[dict] = None, disruptions=None):
        super().__init__()
        self.split = split
        self.holdout = holdout
        self._holdout_fn = HOLDOUTS[holdout] if holdout else None
        self.obs_variant = obs_variant or C.OBS_VARIANT
        self.preset_prob = C.PRESET_PROB if preset_prob is None else preset_prob
        self.logger = logger
        self.policy_name = policy_name
        env, stations, junctions = load_flatland_env(map_path or C.MAP_PATH)
        self.junctions = junctions
        self.mgr = ScenarioManager(env, stations, junctions)
        self.scenario_kind = scenario_kind or C.SCENARIO_KIND
        self.cache = open_cache(C.SCENARIO_CACHE, map_path or C.MAP_PATH)
        self.paired_goals = C.PAIRED_GOALS if paired_goals is None else paired_goals
        self._pair_seed, self._pair_goals = None, []
        self.theta_mode = theta
        self.style_cfg = style_cfg                       # theta distribution (default config.STYLE)
        self.style_beta = (C.STYLE["beta"] if self.obs_variant == "style" else 0.0) \
            if style_beta is None else float(style_beta)
        self.style_on = self.obs_variant == "style" or self.style_beta != 0.0
        if disruptions is None:
            disruptions = C.DISRUPTIONS["enabled"]
        self.disrupt_cfg = (dict(C.DISRUPTIONS) if disruptions is True else dict(disruptions) if disruptions
                            else None)
        if self.disrupt_cfg is not None and holdout:
            raise ValueError("disruptions and holdout cannot be combined")
        n = OBS_SIZE[self.obs_variant]
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self._reset_state()
        self.episode_count = 0

    # ── helpers ───────────────────────────────────────────────────────────

    def _reset_state(self):
        self.goal_name, self.goal_w = None, np.zeros(3, dtype=np.float32)
        self.scenario_seed = None
        self.decision_idx = 0
        self.table = None
        self.conflict = None
        self.options = []
        self.ctx = None
        self.obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        self.m_initial = self.m_prev = None
        self.ep_reward = 0.0
        self.ep_flags = dict(unsolvable=False, truncated=False, invalid_action=False)
        self.n_auto = 0                                  # held-out decisions resolved by the default solver
        self.theta = np.zeros(ST.N_TERMS)
        self.style_feat = None                           # style terms of the 4 options (style on)
        self.clock = 0                                   # step of the last delay (disruptions); 0 = planning time
        self.pending = []                                # delays not yet happened (disruptions)
        self.fired = []                                  # (delay, effect) that happened
        self._event_delta = np.zeros(3)                  # metric change caused by delays since the last decision
        self.disruption_effect = np.zeros(3)             # metric change caused by all delays of the episode

    def _draw_goal(self, goal):
        if goal is not None:
            if isinstance(goal, str):
                return goal, np.asarray(C.GOAL_PRESETS[goal], dtype=np.float32)
            w = np.asarray(goal, dtype=np.float32)
            return "custom", w / w.sum()
        if self.np_random.random() < self.preset_prob:
            name = list(C.GOAL_PRESETS)[int(self.np_random.integers(len(C.GOAL_PRESETS)))]
            return name, np.asarray(C.GOAL_PRESETS[name], dtype=np.float32)
        return "dirichlet", self.np_random.dirichlet(np.ones(3)).astype(np.float32)

    def _next_pair(self, seed, lo, hi):
        """Paired episodes (D61): same scenario seed, next goal from a shuffled list."""
        if not self._pair_goals:
            self._pair_seed = seed if seed is not None and lo <= seed <= hi else int(self.np_random.integers(lo, hi + 1))
            if self.preset_prob >= 1.0:
                names = list(C.GOAL_PRESETS)
                order = self.np_random.permutation(len(names))[:self.paired_goals]
                self._pair_goals = [names[i] for i in order]
            else:
                self._pair_goals = [self._draw_goal(None)[1].tolist() for _ in range(self.paired_goals)]
        return self._pair_seed, self._pair_goals.pop(0)

    def _advance(self):
        """Move to the next decision. Returns 'decision', 'done' or 'unsolvable'.
        With a holdout, decisions in that situation are resolved by the default solver here."""
        for _ in range(MAX_AUTO_RESOLVE):
            if self.clock > 0:                           # after a delay: replan from the state at the clock (K41)
                conflict, options = next_conflict_and_options(self.mgr, self.clock)
            else:
                conflict, options = self.mgr.get_next_conflict_and_options()
            if conflict is None:
                if self.pending:                         # disruptions: the next delay happens
                    self._fire(self.pending.pop(0))
                    continue
                return "done"
            if not options:
                return "unsolvable"
            self.conflict = conflict
            self.options = options
            self.table = map_options(self.mgr.timetable, conflict, options)
            if self.clock > 0:                           # after a delay: options must not change the past
                self.table.mask = [bool(x) for x in open_mask(self.mgr.timetable, self.table, self.clock)]
            if not any(self.table.mask):
                return "unsolvable"
            self.ctx = build_context(self.mgr.timetable, self.mgr.train_infos, self.mgr.priorities, conflict,
                                     self.table.train_a, self.table.train_b, self.junctions,
                                     len(open_conflict_pairs(self.mgr.timetable)), self.decision_idx,
                                     self.mgr.scenario.context, self.goal_w)
            if self._holdout_fn is not None and self._holdout_fn(self.ctx):
                self.mgr.apply_resolution_option(self.mgr.default_choice(options))
                self.n_auto += 1
                continue
            if self.style_on:
                self.style_feat = ST.feature_matrix(ST.option_facts(self.ctx, self.table))
            self.obs = build_obs(self.obs_variant, self.ctx, self.table, self.theta)
            return "decision"
        return "unsolvable"

    def _fire(self, d):
        before = np.asarray(plan_metrics(self.mgr.timetable, self.mgr.train_infos).vector())
        effect = DS.apply(self.mgr.timetable, d)
        change = np.asarray(plan_metrics(self.mgr.timetable, self.mgr.train_infos).vector()) - before
        self._event_delta += change
        self.disruption_effect += change
        self.clock = max(self.clock, d.step)
        self.fired.append((d, effect))

    def _info(self, **extra):
        info = dict(scenario_seed=self.scenario_seed, goal=self.goal_name, goal_w=self.goal_w.tolist(),
                    decision_idx=self.decision_idx, action_mask=self.action_masks(), **extra)
        if self.style_on:
            info["theta"] = self.theta.tolist()
        return info

    def _draw_theta(self, theta):
        if theta is None:
            theta = self.theta_mode
        if theta is None:
            return np.zeros(ST.N_TERMS)
        if isinstance(theta, str):
            if theta != "random":
                raise ValueError(f"theta mode {theta!r}: None, 'random' or a vector")
            return ST.draw_theta(self.np_random, self.style_cfg)
        th = np.asarray(theta, dtype=float)
        if th.shape != (ST.N_TERMS,):
            raise ValueError(f"theta needs {ST.N_TERMS} values ({', '.join(ST.STYLE_TERMS)})")
        return th

    # ── gymnasium API ─────────────────────────────────────────────────────

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        self._reset_state()
        lo, hi = C.SEED_SPLITS[self.split]
        if self.split == "train" and C.TRAIN_POOL:
            hi = min(hi, lo + C.TRAIN_POOL - 1)
        scen_seed, goal = options.get("scenario_seed"), options.get("goal")
        if seed is not None:
            self._pair_goals = []                        # explicit seeding restarts the pairing
        if scen_seed is None and goal is None and self.paired_goals > 1:
            scen_seed, goal = self._next_pair(seed, lo, hi)
        if scen_seed is None:
            scen_seed = seed if seed is not None and lo <= seed <= hi else int(self.np_random.integers(lo, hi + 1))
        self.goal_name, self.goal_w = self._draw_goal(goal)
        self.theta = self._draw_theta(options.get("theta"))
        for attempt in range(100):                      # stage_b always has a conflict; guard anyway
            self.scenario_seed = scen_seed + attempt
            self.mgr.load(self.scenario_kind, self.scenario_seed, resolve=False, cache=self.cache)
            self.n_auto = 0
            self.m_initial = plan_metrics(self.mgr.timetable, self.mgr.train_infos)
            self.clock, self.fired, self._event_delta, self.disruption_effect = 0, [], np.zeros(3), np.zeros(3)
            self.pending = DS.draw(self.mgr.timetable, self.scenario_seed, self.disrupt_cfg) \
                if self.disrupt_cfg is not None else []
            if self._advance() == "decision":
                self.m_prev = self.m_initial if self.n_auto == 0 and not self.fired else \
                    plan_metrics(self.mgr.timetable, self.mgr.train_infos)
                self._event_delta = np.zeros(3)
                break
        else:
            raise RuntimeError(f"no scenario with a decision near seed {scen_seed}")
        self.episode_count += 1
        self._t0 = time.perf_counter()
        return self.obs, self._info()

    def action_masks(self) -> np.ndarray:
        if self.table is None:
            return np.zeros(N_ACTIONS, dtype=bool)
        return np.asarray(self.table.mask, dtype=bool)

    def step(self, action):
        action = int(action)
        t_start = time.perf_counter()
        mask = self.action_masks()
        if not mask[action]:
            self.ep_flags["invalid_action"] = True
            r = -C.UNSOLVABLE_PENALTY
            self.ep_reward += r
            self._log_decision(action, mask, (0.0, 0.0, 0.0), r, t_start)
            self.table = None
            return self.obs, r, True, False, self._end_info()

        option = self.table.slots[action]
        table, conflict, obs, idx = self.table, self.conflict, self.obs, self.decision_idx   # for the log line
        r_style = ST.style_reward(self.style_feat, action, self.theta) if self.style_on else 0.0
        self.mgr.apply_resolution_option(option)
        self.decision_idx += 1
        status = self._advance()                       # may resolve held-out decisions (holdout only)
        m_now = plan_metrics(self.mgr.timetable, self.mgr.train_infos)
        d = tuple(float(x) for x in np.asarray(delta(self.m_prev, m_now)) - self._event_delta)  # delays: no one's choice
        self._event_delta = np.zeros(3)
        r = reward(d, self.goal_w, C.METRIC_SCALES) + self.style_beta * r_style
        self.m_prev = m_now
        self._log_decision(action, mask, d, r, t_start, table, conflict, obs, idx)

        terminated = truncated = False
        if status == "done":
            terminated = True
        elif status == "unsolvable":
            terminated = True
            self.ep_flags["unsolvable"] = True
            r -= C.UNSOLVABLE_PENALTY
        elif self.decision_idx >= C.MAX_DECISIONS:
            truncated = True
            self.ep_flags["truncated"] = True
            r -= C.UNSOLVABLE_PENALTY
        self.ep_reward += r
        extra = dict(delta_m=d, applied=SLOT_NAMES[action])
        if self.style_on:
            extra["style_reward"] = r_style
        if terminated or truncated:
            self.table = None
            return self.obs, r, terminated, truncated, self._end_info(**extra)
        return self.obs, r, False, False, self._info(**extra)

    # ── logging ───────────────────────────────────────────────────────────

    def _log_decision(self, action, mask, d, r, t_start, table=None, conflict=None, obs=None, idx=None):
        if self.logger is None:
            return
        table, c = table or self.table, conflict or self.conflict
        self.logger.decision(
            split=self.split, seed=self.scenario_seed, episode=self.episode_count,
            decision_idx=self.decision_idx if idx is None else idx, policy=self.policy_name,
            goal_w=self.goal_w, obs=self.obs if obs is None else obs, mask=[int(m) for m in mask], action=action,
            conflict=dict(train_a=table.train_a, train_b=table.train_b,
                          cell=list(c.cell), t=int(c.timestep), kind=c.kind),
            delta_m=[round(x, 3) for x in d], reward=round(r, 5),
            wall_ms=round(1000 * (time.perf_counter() - t_start), 2))

    def _end_info(self, **extra):
        final = plan_metrics(self.mgr.timetable, self.mgr.train_infos)
        info = self._info(final_metrics=dict(zip(METRIC_NAMES, final.vector())),
                          missed_connections=final.missed_connections, n_decisions=self.decision_idx,
                          episode_reward=self.ep_reward, n_auto=self.n_auto, **self.ep_flags, **extra)
        if self.disrupt_cfg is not None:
            info["n_disruptions"] = sum(e is not None for _, e in self.fired)
            info["disruption_minutes"] = sum(d.minutes for d, e in self.fired if e is not None)
            info["disruption_effect"] = dict(zip(METRIC_NAMES, self.disruption_effect.tolist()))
        if self.logger is not None:
            self.logger.episode(
                split=self.split, seed=self.scenario_seed, policy=self.policy_name, goal=self.goal_name,
                goal_w=self.goal_w, n_decisions=self.decision_idx,
                n_unsolvable=int(self.ep_flags["unsolvable"]), truncated=self.ep_flags["truncated"],
                invalid_action=self.ep_flags["invalid_action"],
                initial_plan_metrics=list(self.m_initial.vector()), plan_metrics=list(final.vector()),
                missed_connections=final.missed_connections, episode_reward=round(self.ep_reward, 5),
                runtime_s=round(time.perf_counter() - self._t0, 3))
        return info

"""
policies - one interface for every decision maker (master, Policy interface + Benchmark strategies).

    act(obs, mask, ctx, env) -> action id (0 WAIT_A, 1 WAIT_B, 2 REROUTE_A, 3 REROUTE_B)

Competitors (same information as Snoopy: the DecisionContext and the mask):
  B0 random            uniform over valid actions
  B1 fcfs              A (first at the conflict cell) goes: hold B
  B2 class             hold the lower class (express > local > freight > maintenance); reads train type (cue)
  B3 late_first        hold the train with the smaller current delay
  B4 never_reroute     WAIT in B1 order; REROUTE only if no WAIT is valid
  B5 delay_rule        hold the train with the larger buffer to other trains ("more slack")
  B6 passenger_rule    hold the train with fewer passengers (+ transfer passengers x frequency / 10)
  B7 punctuality_rule  hold the train that is already late (> threshold); else B5
  B8 best_rule         per goal, the rule from B1-B7 that scored best on the validation seeds
  B9 tuned_score       per goal, a weighted score of facts about the train an option holds, all in Snoopy's RQ1
                       input (no option costs): passengers, connection at risk, punctual, current delay, followers
                       with a small buffer, reroute; may reroute; weights tuned per goal on the validation seeds
                       (tools/tune_heuristic.py -> config.TUNED_HEURISTIC_FILE, D79 / T1.10)
"Hold train X" = WAIT_X, else REROUTE_X, else WAIT of the other train, else REROUTE of it.
Ties -> B1.

References (never competitors; they use solver outcomes): R1 default solver ranking,
R2 one-step oracle (best option for the current goal), R3 compromise (option closest to
the ideal point over the three scaled metrics, normalized per decision).
"""

from typing import Dict, Optional, Sequence

import numpy as np

from snoopy import config as C
from snoopy.metrics import PUNCTUALITY_THRESHOLD
from snoopy.oracle import branch_outcomes

WAIT_A, WAIT_B, REROUTE_A, REROUTE_B = 0, 1, 2, 3
CLASS_RANK = {"passenger_express": 3, "passenger_local": 2, "freight": 1, "maintenance": 0}


def hold(train: str, mask) -> int:
    """Action that delays train 'A' or 'B' (fixed fallback order)."""
    order = (WAIT_A, REROUTE_A, WAIT_B, REROUTE_B) if train == "A" else (WAIT_B, REROUTE_B, WAIT_A, REROUTE_A)
    for a in order:
        if mask[a]:
            return a
    raise ValueError("no valid action")


class Policy:
    name = "policy"
    uses_goal = False          # rules ignore the goal; R2 and Snoopy use it
    competitor = True

    def act(self, obs, mask, ctx, env=None) -> int:
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "B0_random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, mask, ctx, env=None):
        return int(self.rng.choice(np.flatnonzero(mask)))


class _HoldRule(Policy):
    """Hold the train with the lower key (None = tie -> B1)."""

    def key(self, f):
        raise NotImplementedError

    def act(self, obs, mask, ctx, env=None):
        ka, kb = self.key(ctx.train_a), self.key(ctx.train_b)
        if ka == kb:
            return hold("B", mask)                         # B1: A goes first
        return hold("A" if ka < kb else "B", mask)


class FCFS(Policy):
    name = "B1_fcfs"

    def act(self, obs, mask, ctx, env=None):
        return hold("B", mask)


class ClassPriority(_HoldRule):
    name = "B2_class"

    def key(self, f):
        return CLASS_RANK.get(f.train_type, 2)


class LateFirst(_HoldRule):
    name = "B3_late_first"

    def key(self, f):
        return f.delay                                     # smaller delay is held


class NeverReroute(Policy):
    name = "B4_never_reroute"

    def act(self, obs, mask, ctx, env=None):
        for a in (WAIT_B, WAIT_A):
            if mask[a]:
                return a
        return hold("B", mask)


class DelayRule(_HoldRule):
    name = "B5_delay_rule"

    def key(self, f):
        return -f.buffer                                   # larger buffer is held


class PassengerRule(_HoldRule):
    name = "B6_passenger_rule"

    def key(self, f):
        return f.passengers + f.transfer_passengers * f.connection_frequency / 10


class PunctualityRule(Policy):
    name = "B7_punctuality_rule"

    def act(self, obs, mask, ctx, env=None):
        late_a = ctx.train_a.delay > PUNCTUALITY_THRESHOLD
        late_b = ctx.train_b.delay > PUNCTUALITY_THRESHOLD
        if late_a != late_b:
            return hold("A" if late_a else "B", mask)
        return DelayRule().act(obs, mask, ctx, env)


RULES = [FCFS, ClassPriority, LateFirst, NeverReroute, DelayRule, PassengerRule, PunctualityRule]


class BestRule(Policy):
    """B8: per goal, the rule chosen on the validation seeds (config.BEST_RULE)."""
    name = "B8_best_rule"
    uses_goal = True

    def __init__(self, best: Dict[str, str] = None):
        best = best or C.BEST_RULE
        by_name = {r.name: r for r in RULES}
        self.rules = {goal: by_name[name]() for goal, name in best.items()}

    def act(self, obs, mask, ctx, env=None):
        goal = getattr(env, "goal_name", None)
        rule = self.rules.get(goal) or self.rules.get("balanced") or FCFS()
        return rule.act(obs, mask, ctx, env)


# ---------------- references (use solver outcomes) ----------------

def _slot_of(option, table) -> Optional[int]:
    for k, o in enumerate(table.slots):
        if o is not None and o.train_to_delay == option.train_to_delay \
                and o.resolution_type == option.resolution_type:
            return k
    return None


class DefaultSolver(Policy):
    name = "R1_default"
    competitor = False

    def act(self, obs, mask, ctx, env=None):
        choice = env.mgr.default_choice(env.options)
        k = _slot_of(choice, env.table)
        return k if k is not None and mask[k] else hold("B", mask)


def _outcomes(env):
    slots = [k for k in range(4) if env.table.mask[k]]
    res = branch_outcomes(env.mgr.env, env.mgr.timetable, env.mgr.priorities, env.mgr.train_infos,
                          [env.table.slots[k] for k in slots])
    return slots, res


class Oracle(Policy):
    name = "R2_oracle"
    competitor = False
    uses_goal = True

    def act(self, obs, mask, ctx, env=None):
        slots, res = _outcomes(env)
        costs = [np.inf if m is None else sum(w * v / s for w, v, s in
                                              zip(env.goal_w, m.vector(), C.METRIC_SCALES)) for m in res]
        return slots[int(np.argmin(costs))]


class Compromise(Policy):
    name = "R3_compromise"
    competitor = False

    def act(self, obs, mask, ctx, env=None):
        slots, res = _outcomes(env)
        feas = [(k, np.array(m.vector())) for k, m in zip(slots, res) if m is not None]
        if not feas:
            return slots[0]
        V = np.array([v for _, v in feas])
        lo, hi = V.min(axis=0), V.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        dist = np.linalg.norm((V - lo) / span, axis=1)
        return feas[int(np.argmin(dist))][0]


# ---------------- B9: tuned weighted score (T1.10, D79) ----------------

# Only facts that are in Snoopy's RQ1 input (no option costs), so B9 vs Snoopy = hand-tuned vs learned with the same
# information.
B9_FEATURES = ("held_passengers", "held_connection", "held_punctual", "held_delay", "held_followers", "reroute")


def b9_features(ctx, table) -> np.ndarray:
    """(4, len(B9_FEATURES)) facts of the train an option holds, all in Snoopy's RQ1 input (no option costs):
    passengers / 300; transfer passengers x frequency / 1000, scaled down by its connection slack (1 / (1 + slack / 5),
    0 without transfer passengers); 1 if it is punctual now (it could become late); current delay / 10; followers
    scaled down by its buffer (1 / (1 + buffer / 5)); 1 for a reroute. Rows of invalid slots = 0."""
    F = np.zeros((4, len(B9_FEATURES)))
    for k in range(4):
        if not table.mask[k]:
            continue
        f = ctx.train_a if k in (WAIT_A, REROUTE_A) else ctx.train_b
        conn = (f.transfer_passengers * f.connection_frequency / 1000 / (1 + max(f.connection_slack, 0) / 5)
                if f.transfer_passengers > 0 else 0.0)
        F[k] = (f.passengers / 300, conn, float(f.delay <= PUNCTUALITY_THRESHOLD), f.delay / 10,
                f.followers / (1 + max(f.buffer, 0) / 5), float(k >= REROUTE_A))
    return F


def load_b9_weights(path: str = None) -> Optional[Dict[str, np.ndarray]]:
    """Frozen B9 weights {goal: weights} or None if not tuned yet. A file tuned for other features (e.g. the earlier
    B9 with option costs) is rejected, so it can never be used with these features by mistake."""
    import json
    import os
    path = path or C.TUNED_HEURISTIC_FILE
    if not path or not os.path.exists(path):
        return None
    data = json.load(open(path, encoding="utf-8"))
    if list(data.get("features", B9_FEATURES)) != list(B9_FEATURES):
        raise ValueError(f"{path} was tuned for other features {data.get('features')}; expected {list(B9_FEATURES)}. "
                         "Tune again: python tools/tune_heuristic.py")
    return {g: np.asarray(w, dtype=float) for g, w in data["weights"].items()}


class TunedScore(Policy):
    """B9: per goal, the option with the lowest weighted score w_goal . features (ties -> B1 order). May reroute."""
    name = "B9_tuned_score"
    uses_goal = True
    ORDER = (WAIT_B, REROUTE_B, WAIT_A, REROUTE_A)      # tie-break: B1 (hold B first)

    def __init__(self, weights: Dict[str, Sequence[float]] = None):
        w = weights if weights is not None else load_b9_weights()
        if w is None:
            raise FileNotFoundError(f"B9 not tuned yet: run tools/tune_heuristic.py ({C.TUNED_HEURISTIC_FILE})")
        self.weights = {g: np.asarray(v, dtype=float) for g, v in w.items()}

    def act(self, obs, mask, ctx, env=None):
        goal = getattr(env, "goal_name", None)
        w = self.weights.get(goal, self.weights.get("balanced"))
        score = b9_features(ctx, env.table) @ w
        valid = [k for k in self.ORDER if mask[k]]
        return min(valid, key=lambda k: (score[k], valid.index(k)))


ALL_BASELINES = [RandomPolicy] + RULES + [DefaultSolver, Oracle, Compromise]


def tuned_baselines():
    """[TunedScore] if its weights exist."""
    return [TunedScore] if load_b9_weights() is not None else []


def available_baselines():
    """ALL_BASELINES + B9 if its weights exist (evaluation scripts)."""
    return ALL_BASELINES + tuned_baselines()

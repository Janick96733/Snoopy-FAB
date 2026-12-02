"""
oracle - one-step lookahead reference (R2): for one decision, apply every
valid option to a copy of the timetable, finish the episode with the default
solver and compute the plan metrics. Used for the Phase 3 goal-disagreement
statistic and later as the R2 reference (never a competitor, never in the
observation).
"""

import copy
from typing import Dict, List, Optional, Sequence, Tuple

from snoopy.adapter import apply_resolution, finish_with_default_solver
from snoopy.metrics import EpisodeMetrics, METRIC_NAMES, plan_metrics


def branch_outcomes(env, timetable, priorities: Dict, train_infos: Dict,
                    options: Sequence) -> List[Optional[EpisodeMetrics]]:
    """Plan metrics after each option + default solver to the end (None = solver failed)."""
    out = []
    for option in options:
        tt = copy.deepcopy(timetable)
        apply_resolution(tt, option, env)
        ok = finish_with_default_solver(env, tt, priorities, train_infos)
        out.append(plan_metrics(tt, train_infos) if ok else None)
    return out


def best_options(outcomes: Sequence[Optional[EpisodeMetrics]], weights: Sequence[float],
                 scales: Sequence[float] = (1.0, 1.0, 1.0), tol: float = 1e-9) -> List[int]:
    """Indices of the options with the lowest weighted scaled cost (ties kept)."""
    costs = []
    for m in outcomes:
        if m is None:
            costs.append(float("inf"))
        else:
            costs.append(sum(w * v / s for w, v, s in zip(weights, m.vector(), scales)))
    best = min(costs) if costs else float("inf")
    if best == float("inf"):
        return []
    return [i for i, c in enumerate(costs) if c <= best + tol]


PURE_GOALS = {name: tuple(1.0 if j == i else 0.0 for j in range(len(METRIC_NAMES)))
              for i, name in enumerate(METRIC_NAMES)}


def goal_disagreement(outcomes) -> Tuple[bool, Dict[str, List[int]]]:
    """
    True if no single option is best for all three pure goals at once
    (the goals disagree on the best action). Also returns the best set per goal.
    """
    best = {g: best_options(outcomes, w) for g, w in PURE_GOALS.items()}
    sets = [set(b) for b in best.values() if b]
    disagree = bool(sets) and not set.intersection(*sets)
    return disagree, best


# ---------------- per-decision outcome matrix (4e probes) ----------------

def outcome_matrix(env):
    """Final plan metrics per action slot (4 x 3, nan = invalid slot or solver failed) for the
    current decision of a SnoopyEnv: each valid option, then the default solver to the end."""
    import numpy as np
    out = np.full((4, len(METRIC_NAMES)), np.nan)
    slots = [k for k in range(4) if env.table.mask[k]]
    res = branch_outcomes(env.mgr.env, env.mgr.timetable, env.mgr.priorities, env.mgr.train_infos,
                          [env.table.slots[k] for k in slots])
    for k, m in zip(slots, res):
        if m is not None:
            out[k] = m.vector()
    return out


def slot_costs(outcome, weights, scales):
    """Scaled goal cost per slot (nan where the outcome is nan)."""
    import numpy as np
    return (np.asarray(outcome) / np.asarray(scales)) @ np.asarray(weights)


def best_slots(outcome, weights, scales, tol: float = 1e-9) -> set:
    import numpy as np
    c = slot_costs(outcome, weights, scales)
    if np.all(np.isnan(c)):
        return set()
    m = np.nanmin(c)
    return {k for k in range(len(c)) if not np.isnan(c[k]) and c[k] <= m + tol}


def normalized_regret(outcome, weights, scales, k: int) -> Optional[float]:
    """0 = best slot, 1 = worst valid slot; None if all valid slots are equally good."""
    import numpy as np
    c = slot_costs(outcome, weights, scales)
    ok = ~np.isnan(c)
    if not ok.any():
        return None
    lo, hi = np.min(c[ok]), np.max(c[ok])
    if hi <= lo:
        return None
    return 1.0 if np.isnan(c[k]) else float((c[k] - lo) / (hi - lo))

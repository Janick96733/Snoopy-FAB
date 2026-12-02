"""
style - decision-style terms for RQ2 Study 2 (D69). Pure functions.

A dispatcher's style is a weight vector theta over STYLE_TERMS (negative = avoid, positive = prefer).
Each term rates the chosen option itself, from facts known at decision time for the held train:

  reroute             1 if the option reroutes the held train
  extra_minutes       immediate extra delay of the held train (minutes / 10)
  class_minutes       extra delay x train class (express 1, local 2/3, freight 1/3, maintenance 0)
  passenger_minutes   extra delay x passengers on the held train (/ 300)
  connection_broken   1 if the held train then misses its connection
  late_train_minutes  extra delay for a train that is already late (> LATE_THRESHOLD)
  freight_minutes     extra delay for a freight train
  fcfs_when_busy      1 if the option is the first-come-first-served choice and the network is busy

Style reward (env, after the decision, like the KPI reward): beta * theta . features(chosen option).
Policy input (obs variant "style"): train type of both trains, the local option facts (valid,
immediate extra delay, misses connection) and theta. Network-wide outcomes per option never enter.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from snoopy import config as C

STYLE_TERMS = ("reroute", "extra_minutes", "class_minutes", "passenger_minutes", "connection_broken",
               "late_train_minutes", "freight_minutes", "fcfs_when_busy")
N_TERMS = len(STYLE_TERMS)
CLASS_RANK = {"passenger_express": 3, "passenger_local": 2, "freight": 1, "maintenance": 0}
TYPES = ("passenger_express", "passenger_local", "freight", "maintenance")
LATE_THRESHOLD = 5          # minutes: "already late"
BUSY_CONFLICTS = 3          # open conflict pairs from which the network counts as busy
MINUTES_CAP = 30.0          # extra delay above this is treated as 30 (features and input)
FCFS_ORDER = (1, 3, 0, 2)   # first come, first served: hold B (WAIT_B, REROUTE_B), else A (rule B1)
N_OBS = 2 * len(TYPES) + 3 * 4 + N_TERMS


@dataclass
class OptionFacts:
    slot: int
    held: str                 # "A" or "B"
    reroute: bool
    extra: float              # immediate extra delay of the held train (minutes)
    train_type: str
    passengers: int
    transfer: int
    slack: int
    late: int                 # delay of the held train before the decision
    fcfs: bool                # this option is the first-come-first-served choice
    busy: bool

    @property
    def misses_connection(self) -> bool:
        return self.transfer > 0 and self.extra > self.slack


def option_facts(ctx, table) -> List[Optional[OptionFacts]]:
    """Local facts of the 4 action slots (None = invalid)."""
    mask = list(table.mask)
    fcfs = next((k for k in FCFS_ORDER if mask[k]), None)
    busy = ctx.open_conflicts >= BUSY_CONFLICTS
    out = []
    for k in range(4):
        if not mask[k]:
            out.append(None)
            continue
        f = ctx.train_a if k in (0, 2) else ctx.train_b
        out.append(OptionFacts(slot=k, held="A" if k in (0, 2) else "B", reroute=k >= 2,
                               extra=float(max(table.slots[k].delay_added, 0)), train_type=f.train_type,
                               passengers=int(f.passengers), transfer=int(f.transfer_passengers),
                               slack=int(f.connection_slack), late=int(f.delay), fcfs=k == fcfs, busy=busy))
    return out


def features(o: Optional[OptionFacts]) -> np.ndarray:
    """Style term values of one option (zeros for an invalid slot)."""
    if o is None:
        return np.zeros(N_TERMS)
    a = min(o.extra, MINUTES_CAP) / 10
    return np.array([float(o.reroute), a, a * CLASS_RANK.get(o.train_type, 2) / 3, a * o.passengers / 300,
                     float(o.misses_connection), a * (o.late > LATE_THRESHOLD), a * (o.train_type == "freight"),
                     float(o.fcfs and o.busy)])


def feature_matrix(facts: Sequence[Optional[OptionFacts]]) -> np.ndarray:
    return np.stack([features(o) for o in facts])


def obs_part(ctx, facts: Sequence[Optional[OptionFacts]], theta) -> List[float]:
    """Extra policy input of the "style" variant: train types (A, B), option facts, theta / THETA_CLIP."""
    v = []
    for f in (ctx.train_a, ctx.train_b):
        v += [1.0 if f.train_type == t else 0.0 for t in TYPES]
    for o in facts:
        v += [0.0, 0.0, 0.0] if o is None else [1.0, min(o.extra, MINUTES_CAP) / MINUTES_CAP,
                                                float(o.misses_connection)]
    th = np.clip(np.asarray(theta, dtype=float), -C.STYLE["theta_clip"], C.STYLE["theta_clip"])
    return v + list(th / C.STYLE["theta_clip"])


def draw_theta(rng, cfg=None) -> np.ndarray:
    """Training distribution of theta: theta = 0 with probability theta0_share (no personal style),
    otherwise per term normal(0, sd), zero with probability zero_prob, clipped. cfg: config.STYLE by default."""
    s = cfg or C.STYLE
    if rng.random() < s.get("theta0_share", 0.0):
        return np.zeros(N_TERMS)
    th = rng.normal(0.0, s["theta_sd"], N_TERMS)
    th[rng.random(N_TERMS) < s["zero_prob"]] = 0.0
    return np.clip(th, -s["theta_clip"], s["theta_clip"])


def style_reward(feat: np.ndarray, action: int, theta) -> float:
    return float(np.asarray(theta, dtype=float) @ feat[int(action)])
